# ALVIS Fine-tuning and Alignment

This package adds supervised instruction fine-tuning (SFT) and Direct Preference
Optimization (DPO) on top of the pretrained model and Layer 5 trainer. It does
not include an instruction or preference corpus; supply data with permission
for the intended use and preserve provenance/license metadata.

## Conversation format and SFT

Conversations use ordered `system`, `user`, and `assistant` messages.
`format_conversation` renders deterministic role headers. The SFT encoder
tokenizes each message segment in order, adds BOS/EOS framing, and masks
system/user tokens with `-100`, so the next-token loss is applied to assistant
responses only. Variable-length examples are padded with ignored labels.

JSONL examples may use either:

```json
{"prompt":"Explain gravity simply.","response":"Gravity is an attractive force between masses."}
{"messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"Summarize this."},{"role":"assistant","content":"Here is the summary."}]}
```

Use `SupervisedFineTuningDataset`, `collate_supervised`, and the Layer 5
`Trainer`. `run_supervised_finetuning` evaluates after each epoch and saves
the checkpoint with the lowest validation loss.

## Preference data and DPO

Preference JSONL rows require `prompt`, `chosen`, and `rejected` strings.
`PreferencePairDataset` builds chosen/rejected sequences and response masks;
`collate_preference_pairs` pads both sides. DPO uses the frozen reference
model and trains the policy to increase the chosen-vs-rejected log-probability
margin relative to that reference.

```python
from torch.utils.data import DataLoader
from alvis.brain.finetuning import PreferencePairDataset, collate_preference_pairs, DPOTrainer

pairs = PreferencePairDataset(preference_examples, tokenizer, max_length=1024)
loader = DataLoader(pairs, batch_size=2, collate_fn=collate_preference_pairs)
reference = load_pretrained_model(...)
policy = load_pretrained_model(...)
optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-6)
trainer = DPOTrainer(policy, reference, optimizer, beta=0.1)
for batch in loader:
    print(trainer.train_step(batch))
```

The reference model is frozen and evaluated without gradients. DPO uses summed
response-token log probabilities and the standard logistic objective, with
optional label smoothing. Keep the reference checkpoint fixed for a DPO run.

## Behavioral alignment and evaluation

Refusal examples, policy-compliant responses, and preference pairs can be
included in the user-supplied SFT/preference corpora. This package provides
the mechanisms to train on those examples; it does not claim that a generic
refusal policy or robust alignment has been achieved. Evaluate behavior on
held-out safety, instruction-following, and preference sets before deployment.

## Limitations

- In-memory datasets; no distributed or streaming SFT/DPO.
- No reward-model training or PPO implementation; DPO is the implemented
  preference-optimization method.
- No automatic conversation-template compatibility with third-party model
  formats; use the documented ALVIS role format.
- No alignment quality claim without a real, documented dataset and evaluation.

## Acceptance criteria

- [x] Conversation role validation and deterministic formatting.
- [x] Supervised instruction examples and response-only loss masking.
- [x] Padding-aware SFT batches and validation-based checkpoint selection.
- [x] Chosen/rejected preference dataset and response-token masks.
- [x] DPO objective, frozen reference model, training and evaluation metrics.
- [x] Tests for formatting, masking, datasets, DPO gradients, and trainer.
- [ ] Measured alignment/refusal performance on representative held-out sets.
