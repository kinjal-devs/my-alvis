import unittest
import torch

from alvis.brain.neural_network import ALVISTransformerLM, TransformerConfig
from alvis.brain.tokenizer import Tokenizer

class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.config = TransformerConfig(
            vocab_size=300, d_model=32, n_heads=4, n_layers=2,
            d_ff=64, max_seq_len=32, dropout=0.0,
        )
        self.model = ALVISTransformerLM(self.config)

    def test_logits_have_vocabulary_dimension(self):
        ids = torch.randint(4, 300, (2, 7))
        result = self.model(ids)
        self.assertEqual(tuple(result["logits"].shape), (2, 7, 300))
        self.assertIsNone(result["loss"])

    def test_next_token_loss_and_backward(self):
        ids = torch.randint(4, 300, (2, 8))
        result = self.model(ids, labels=ids)
        self.assertEqual(result["loss"].ndim, 0)
        self.assertTrue(torch.isfinite(result["loss"]))
        result["loss"].backward()
        self.assertIsNotNone(self.model.token_embeddings.embedding.weight.grad)

    def test_weight_tying(self):
        self.assertIs(self.model.token_embeddings.embedding.weight, self.model.output_head.projection.weight)

    def test_padding_embedding_remains_zero_after_model_init(self):
        row = self.model.token_embeddings.embedding.weight[0]
        self.assertTrue(torch.equal(row, torch.zeros_like(row)))

    def test_padding_embedding_stays_zero_after_optimizer_step(self):
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
        ids = torch.randint(4, 300, (2, 8))
        loss = self.model(ids, labels=ids)["loss"]
        loss.backward()
        optimizer.step()
        row = self.model.token_embeddings.embedding.weight[0]
        self.assertTrue(torch.equal(row, torch.zeros_like(row)))

    def test_rejects_out_of_range_token(self):
        with self.assertRaises(ValueError):
            self.model(torch.tensor([[300]]))

    def test_rejects_sequence_too_long(self):
        with self.assertRaises(ValueError):
            self.model(torch.ones((1, 33), dtype=torch.long))

    def test_rejects_empty_attention_rows(self):
        with self.assertRaises(ValueError):
            self.model(torch.tensor([[1, 2, 3]]), attention_mask=torch.tensor([[False, False, False]]))

    def test_greedy_generation(self):
        prompt = torch.tensor([[1, 8, 9]])
        generated = self.model.generate(prompt, max_new_tokens=4)
        self.assertEqual(tuple(generated.shape), (1, 7))
        self.assertTrue(torch.equal(generated[:, :3], prompt))

    def test_generation_restores_training_mode(self):
        self.model.train()
        self.model.generate(torch.tensor([[1, 8]]), max_new_tokens=1)
        self.assertTrue(self.model.training)

    def test_tokenizer_vocabulary_integration(self):
        tokenizer = Tokenizer()
        config = TransformerConfig(vocab_size=tokenizer.vocab_size, d_model=16, n_heads=4, n_layers=1, max_seq_len=64, dropout=0.0)
        model = ALVISTransformerLM(config)
        token_ids = tokenizer.encode("ALVIS नमस्ते")
        output = model(torch.tensor([token_ids], dtype=torch.long))
        self.assertEqual(output["logits"].shape[-1], tokenizer.vocab_size)

    def test_model_can_move_dtype(self):
        model = self.model.to(dtype=torch.float64)
        ids = torch.randint(4, 300, (1, 4))
        self.assertEqual(model(ids)["logits"].dtype, torch.float64)

if __name__ == "__main__":
    unittest.main()
