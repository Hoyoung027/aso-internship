"""Verify experimental boundaries and state reset, not just helper arithmetic."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from benchmark_b import Inference, Codec, build_sequence, region, run_case, stats


def tiny_model(device='cpu'):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(17)
    config = LlamaConfig(vocab_size=64, hidden_size=64, intermediate_size=128,
                         num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1,
                         max_position_embeddings=256, attention_bias=False)
    config._attn_implementation = 'sdpa'
    return LlamaForCausalLM(config).eval().to(device=device, dtype=torch.bfloat16)


class PlanTests(unittest.TestCase):
    def test_regions_exclude_past_from_b3(self):
        self.assertEqual(region('b1', 512), (0, 512))
        self.assertEqual(region('b2', 512), (0, 512))
        self.assertEqual(region('b3', 512), (512, 576))
        for scenario, context in (('b4', 64), ('b1', 65), ('b2', 0)):
            with self.assertRaises(ValueError):
                region(scenario, context)

    def test_input_is_same_prefix_for_all_contexts(self):
        stream = list(range(10000))
        a = build_sequence(stream, [77], 512)
        b = build_sequence(stream, [77], 2048)
        self.assertEqual(len(a), 512)
        self.assertEqual(a, b[:512])
        with self.assertRaises(ValueError):
            build_sequence([1], [77], 64)

    def test_sample_statistics_and_counts(self):
        summary = stats(list(range(1, 101)))
        self.assertEqual(summary['n'], 100)
        self.assertEqual(summary['p50'], 50.5)
        self.assertAlmostEqual(summary['p95'], 95.05)


class StateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model = tiny_model()
        cls.ids = (torch.arange(64) % 64).unsqueeze(0)

    @torch.inference_mode()
    def test_b2_resets_every_step_and_does_not_touch_past(self):
        state = Inference(self.model, self.ids, 'b2')
        past = [t.clone() for t in state.sources(0, 64)]
        tokens = []
        for _ in range(3):
            state.reset()
            self.assertEqual(state.pos.item(), 64)
            state.run()
            self.assertEqual(state.pos.item(), 65)
            tokens.append(state.generated.clone())
        self.assertEqual(state.capacity, 65)
        self.assertTrue(all(torch.equal(tokens[0], t) for t in tokens))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(past, state.sources(0, 64))))

    @torch.inference_mode()
    def test_b3_masks_stale_future_slots_and_matches_dynamic_reference(self):
        from transformers import DynamicCache
        state = Inference(self.model, self.ids, 'b3')
        # A prior window left garbage in all future slots: mask must exclude it.
        for pair in state.cache.layers:
            pair.keys[:, :, 64:].fill_(50)
            pair.values[:, :, 64:].fill_(-50)
        state.reset()
        state.run()
        expected = state.generated.clone()
        self.assertEqual(state.pos.item(), 128)
        self.assertEqual(state.capacity, 128)
        self.assertTrue(all(t.shape == (1, 1, 64, 64) for t in state.sources(*region('b3', 64))))
        cache = DynamicCache(config=self.model.config)
        out = self.model(input_ids=self.ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        actual = []
        for _ in range(64):
            out = self.model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1)
            token = out.logits[:, -1].argmax(-1, keepdim=True)
            actual.append(token.clone())
        self.assertTrue(torch.equal(expected, torch.cat(actual, dim=1)))
        for original, reference in zip(state.sources(64, 128),
                [t[:, :, 64:] for layer in cache.layers for t in (layer.keys, layer.values)]):
            torch.testing.assert_close(original, reference, rtol=0, atol=0)
        state.reset()
        state.run()
        self.assertTrue(torch.equal(expected, state.generated))

    @torch.inference_mode()
    def test_b1_reuses_exact_T_storage_and_overwrites_all_slots(self):
        state = Inference(self.model, self.ids, 'b1')
        expected = [t.clone() for t in state.sources(0, 64)]
        for layer in state.cache.layers:
            layer.keys.fill_(20)
            layer.values.fill_(-20)
        state.run()
        self.assertEqual(state.capacity, 64)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(expected, state.sources(0, 64))))


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class CudaRunnerTests(unittest.TestCase):
    @torch.inference_mode()
    def test_all_scenarios_full_window_graph_and_timer_sample_counts(self):
        model = tiny_model('cuda')
        ids = (torch.arange(64, device='cuda') % 64).unsqueeze(0)
        for scenario in ('b1', 'b2', 'b3'):
            with self.subTest(scenario=scenario):
                args = SimpleNamespace(scenario=scenario, context=64, modes=['eager', 'graph'],
                                       warmup=1, repeats=2, trials=1, seed=1)
                rows, raw, failures = run_case(model, ids, [117, 117], args)
                self.assertEqual(failures, [], 'Both modes must capture and match eager KV bits')
                self.assertEqual(len(rows), 4)
                self.assertEqual(len(raw), 2 * 3 * 2 * 2)
                for row in rows:
                    self.assertEqual(row['codec_n'], 2)
                    self.assertEqual(row['inference_n'], 2)
                    self.assertEqual(row['original_kv_bytes'], 2 * 64 * 64 * 2)
                    self.assertEqual(row['cache_capacity'], 128 if scenario == 'b3' else (65 if scenario == 'b2' else 64))

    @torch.inference_mode()
    def test_b2_uses_only_compact_decoder_inputs(self):
        source = torch.randn(1, 1, 64, 64, device='cuda', dtype=torch.bfloat16)
        codec = Codec([source], [117], 'b2')
        self.assertEqual(codec.encoded, [])
        self.assertEqual(len(codec.inputs[0].arrays), 7)
        self.assertEqual(sum(a.numel()*a.element_size() for a in codec.inputs[0].arrays), codec.stored_bytes)
        codec.run()
        codec.verify()


if __name__ == '__main__':
    unittest.main()
