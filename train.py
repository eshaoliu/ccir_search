import os
import re
import json
import math
import random
import logging
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MODEL_PATH = "/root/autodl-tmp/models/Qwen3-Embedding-0.6B"
DATA_PATH = "/root/autodl-tmp/datasets/LRAT-Train/LRAT-training-pairs.jsonl"
OUTPUT_DIR = "/root/autodl-tmp/output/LRAT-Qwen3-Embedding-0.6B"

QUERY_PROMPT = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
MAX_SEQ_LEN = 256
NUM_NEGS = 3
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 8
NUM_EPOCHS = 3
LR = 2e-5
TEMPERATURE = 0.02
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05
LOGGING_STEPS = 10
SAVE_STEPS = 500


class LRATDataset(Dataset):
    def __init__(self, data_path, num_negs=NUM_NEGS):
        self.data = []
        self.num_negs = num_negs
        with open(data_path) as f:
            for line in f:
                item = json.loads(line)
                if not item.get("satisfied", True):
                    continue
                if not item["pos"]:
                    continue
                self.data.append(item)
        logger.info(f"Loaded {len(self.data)} training samples (filtered by satisfied=True)")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        query = QUERY_PROMPT + item["query"]
        pos = item["pos"][0]
        negs = item["neg"]
        if len(negs) >= self.num_negs:
            sampled_negs = random.sample(negs, self.num_negs)
        else:
            sampled_negs = random.choices(negs, k=self.num_negs)
        weight = item.get("reweight_rate", 1.0)
        return {"query": query, "pos": pos, "negs": sampled_negs, "weight": weight}


def collate_fn(batch, tokenizer):
    queries = [item["query"] for item in batch]
    pos_docs = [item["pos"] for item in batch]
    neg_docs = []
    for item in batch:
        neg_docs.extend(item["negs"])

    num_queries = len(queries)
    all_texts = queries + pos_docs + neg_docs

    enc = tokenizer(all_texts, max_length=MAX_SEQ_LEN, truncation=True,
                    padding=True, return_tensors="pt")
    weights = torch.tensor([item["weight"] for item in batch], dtype=torch.float32)

    return {
        "input": enc,
        "weights": weights,
        "num_queries": num_queries,
        "num_pos": len(pos_docs),
        "num_negs_per_query": len(batch[0]["negs"]),
    }


def last_token_pool(last_hidden_states, attention_mask):
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


def get_embeddings(model, input_dict):
    outputs = model(**input_dict)
    last_hidden = outputs.last_hidden_state
    pooled = last_token_pool(last_hidden, input_dict["attention_mask"])
    return F.normalize(pooled, p=2, dim=-1)


def compute_loss(query_embeds, doc_embeds, weights, temperature):
    sim = query_embeds @ doc_embeds.T / temperature
    num_queries = query_embeds.shape[0]
    targets = torch.arange(num_queries, device=query_embeds.device)
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    per_sample_loss = loss_fn(sim, targets)
    return (per_sample_loss * weights).mean()


def save_model(accelerator, model, tokenizer, output_dir):
    accelerator.wait_for_everyone()
    unwrapped = accelerator.unwrap_model(model)
    if accelerator.is_main_process:
        os.makedirs(output_dir, exist_ok=True)
        unwrapped.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        logger.info(f"Model saved to {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume_from_checkpoint", type=str, default=None,
                        help="Path to checkpoint dir (e.g. output/LRAT-Qwen3-Embedding-0.6B/checkpoint-1000)")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(42)
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        kwargs_handlers=[ddp_kwargs],
    )

    initial_global_step = 0
    resume_model_path = MODEL_PATH
    if args.resume_from_checkpoint and os.path.isdir(args.resume_from_checkpoint):
        # Extract step number from checkpoint dir name, e.g. checkpoint-1000
        ckpt_name = os.path.basename(args.resume_from_checkpoint)
        m = re.search(r"checkpoint-(\d+)", ckpt_name)
        if m:
            initial_global_step = int(m.group(1))
            if accelerator.is_main_process:
                logger.info(f"Resuming from checkpoint: {args.resume_from_checkpoint}, step={initial_global_step}")
        resume_model_path = args.resume_from_checkpoint
    elif args.resume_from_checkpoint:
        if accelerator.is_main_process:
            logger.warning(f"Resume checkpoint not found: {args.resume_from_checkpoint}")

    logger.info(f"Loading tokenizer from {MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

    logger.info(f"Loading model from {resume_model_path}")
    model = AutoModel.from_pretrained(resume_model_path, dtype=torch.bfloat16)
    model.config.pad_token_id = tokenizer.pad_token_id

    logger.info(f"Loading dataset from {DATA_PATH}")
    train_dataset = LRATDataset(DATA_PATH)

    def collate_wrapper(batch):
        return collate_fn(batch, tokenizer)

    train_dataloader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_wrapper, num_workers=2, pin_memory=True, drop_last=True,
    )

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / GRAD_ACCUM_STEPS)
    total_steps = num_update_steps_per_epoch * NUM_EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)

    logger.info(f"Training steps: total={total_steps}, warmup={warmup_steps}, "
                f"per_epoch={num_update_steps_per_epoch}")

    no_decay = {"bias", "layer_norm", "LayerNorm"}
    optimizer_grouped = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": WEIGHT_DECAY},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped, lr=LR)

    # When resuming with last_epoch > -1, LambdaLR expects 'initial_lr' in param_groups.
    if initial_global_step > 0:
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])

    from transformers import get_cosine_schedule_with_warmup
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, warmup_steps, total_steps,
        last_epoch=max(initial_global_step - 1, -1)
    )

    model, optimizer, train_dataloader = accelerator.prepare(model, optimizer, train_dataloader)

    # Try to load full accelerator state (optimizer, scheduler, rng) if available.
    # Existing checkpoints only contain HF model weights, so this will gracefully fall back.
    accel_state_dir = os.path.join(OUTPUT_DIR, f"checkpoint-{initial_global_step}", "accelerator_state")
    if initial_global_step > 0 and os.path.isdir(accel_state_dir):
        accelerator.load_state(accel_state_dir)
        if accelerator.is_main_process:
            logger.info(f"Loaded accelerator state from {accel_state_dir}")

    global_step = initial_global_step
    total_loss = 0.0
    log_loss = 0.0
    log_steps = 0

    # When resuming, compute how many local batches per GPU we need to skip
    # across epochs so we don't re-train on already-seen samples.
    batches_to_skip_total = initial_global_step * GRAD_ACCUM_STEPS

    for epoch in range(NUM_EPOCHS):
        model.train()
        train_iter = iter(train_dataloader)

        if batches_to_skip_total > 0:
            local_batches_per_epoch = len(train_dataloader)
            skip_this_epoch = min(batches_to_skip_total, local_batches_per_epoch)
            if accelerator.is_main_process:
                logger.info(f"Epoch {epoch+1}: skipping first {skip_this_epoch} batches (remaining to skip: {batches_to_skip_total})")
            for _ in range(skip_this_epoch):
                try:
                    next(train_iter)
                except StopIteration:
                    break
            batches_to_skip_total -= skip_this_epoch

        for step, batch in enumerate(train_iter):
            with accelerator.accumulate(model):
                all_embeds = get_embeddings(model, batch["input"])

                nq = batch["num_queries"]
                np_ = batch["num_pos"]
                query_embeds = all_embeds[:nq]
                pos_embeds = all_embeds[nq:nq + np_]
                neg_embeds = all_embeds[nq + np_:]

                doc_embeds = torch.cat([pos_embeds, neg_embeds], dim=0)
                weights = batch["weights"].to(query_embeds.dtype)
                loss = compute_loss(query_embeds, doc_embeds, weights, TEMPERATURE)

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1
                total_loss += loss.item()
                log_loss += loss.item()
                log_steps += 1

                if global_step % LOGGING_STEPS == 0:
                    avg_loss = log_loss / log_steps
                    lr = scheduler.get_last_lr()[0]
                    logger.info(f"Epoch {epoch+1} | Step {global_step}/{total_steps} | "
                                f"Loss: {avg_loss:.4f} | LR: {lr:.2e}")
                    log_loss = 0.0
                    log_steps = 0

                if global_step % SAVE_STEPS == 0:
                    ckpt_dir = os.path.join(OUTPUT_DIR, f"checkpoint-{global_step}")
                    save_model(accelerator, model, tokenizer, ckpt_dir)
                    # Also save accelerator state (optimizer/scheduler/rng) for true resume
                    accelerator.save_state(os.path.join(ckpt_dir, "accelerator_state"))

        logger.info(f"Epoch {epoch+1} completed. Avg loss: {total_loss / max(global_step, 1):.4f}")

    save_model(accelerator, model, tokenizer, os.path.join(OUTPUT_DIR, "final"))
    logger.info("Training completed!")


if __name__ == "__main__":
    main()
