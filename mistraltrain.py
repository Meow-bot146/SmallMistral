import torch
import signal
import sys
from transformers import MistralConfig, MistralForCausalLM, PreTrainedTokenizerFast, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from datasets import load_dataset
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

# Load dataset for tokenizer training
tokenizer_dataset = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)

def train_tokenizer(dataset, vocab_size=8192):
    raw_tokenizer = Tokenizer(models.BPE())
    raw_tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
    
    def batch_iterator(batch_size=1000):
        for i, item in enumerate(dataset):
            if i >= 100000: 
                break
            yield item["text"]
            
    raw_tokenizer.train_from_iterator(batch_iterator(), trainer=trainer)
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw_tokenizer, 
        bos_token="<s>", 
        eos_token="</s>", 
        unk_token="<unk>", 
        pad_token="<pad>"
    )
    return fast_tokenizer

print("Training tokenizer...")
tokenizer = train_tokenizer(tokenizer_dataset)
tokenizer.save_pretrained("./tokenizer_cache")

# Reload fresh dataset for training - take subset to avoid OOM
dataset = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)
dataset = dataset.take(10000000)  # 10M samples should be enough

config = MistralConfig(
    vocab_size=len(tokenizer),
    hidden_size=256,
    intermediate_size=1024,
    num_hidden_layers=4,
    num_attention_heads=8,
    num_key_value_heads=4,
    max_position_embeddings=512,
    rms_norm_eps=1e-6,
)

model = MistralForCausalLM(config)
print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=512, padding=False)

print("Tokenizing dataset...")
tokenized_dataset = dataset.map(
    tokenize_function, 
    batched=True, 
    remove_columns=["text", "id", "dump", "url", "date", "file_path", "language", "language_score", "token_count"]
)

class ScratchTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_save_step = 0
        
    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        
        # Save every 5000 steps
        if self.state.global_step - self.last_save_step >= 5000:
            self.save_checkpoint()
            self.last_save_step = self.state.global_step
            
        return loss
    
    def save_checkpoint(self):
        print(f"\n[Saving checkpoint at step {self.state.global_step}]")
        self.model.save_pretrained(f"./tinymistral_step{self.state.global_step}")
        self.tokenizer.save_pretrained(f"./tinymistral_step{self.state.global_step}")

args = TrainingArguments(
    output_dir="./tinymistral_checkpoints",
    per_device_train_batch_size=8,  # Reduced from 16
    max_steps=500000,
    logging_steps=100,
    save_steps=10000,
    save_total_limit=3,
    learning_rate=5e-4,
    weight_decay=0.1,
    warmup_steps=1000,
    lr_scheduler_type="cosine",
    fp16=torch.cuda.is_available(),
    gradient_accumulation_steps=8,  # Increased to compensate
    dataloader_num_workers=0,  # No workers to avoid OOM
)

trainer = ScratchTrainer(
    model=model,
    args=args,
    train_dataset=tokenized_dataset,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
)

def save_final():
    print("\nSaving final model...")
    model.save_pretrained("./tinymistral_final")
    tokenizer.save_pretrained("./tinymistral_final")
    print("Done.")

try:
    trainer.train()
    save_final()
except KeyboardInterrupt:
    save_final()
