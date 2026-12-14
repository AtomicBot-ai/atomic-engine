"""Mac poly controls and GGUF-derived memory estimates; no GPU/network/model payloads."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tools import metal_poly_setup as P
from tools import test_setup_mac as H

M = H.M


def args(*argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('--family')
    P.add_arguments(parser)
    return parser.parse_args(argv)


def header(draft=True):
    meta = {'general.architecture': 'qwen35moe', 'qwen35moe.block_count': 41 if draft else 40,
            'qwen35moe.nextn_predict_layers': int(draft), 'qwen35moe.attention.head_count_kv': 2,
            'qwen35moe.attention.key_length': 256, 'qwen35moe.attention.value_length': 256, 'qwen35moe.ssm.state_size': 128,
            'qwen35moe.ssm.group_count': 16, 'qwen35moe.ssm.time_step_rank': 32,
            'qwen35moe.ssm.inner_size': 4096}
    names = [f'blk.{i}.attn_k.weight' if i % 4 == 3 or i == 40 else f'blk.{i}.attn_qkv.weight'
             for i in range(41 if draft else 40)]
    if draft:
        names.append('blk.40.nextn.eh_proj.weight')
    return SimpleNamespace(metadata=meta, tensors=[SimpleNamespace(name=n) for n in names])


class Options(unittest.TestCase):
    def setUp(self):
        H.no_feed(self)               # the installer runs below call test_setup_mac's tests directly, without their setUp

    def test_defaults_enable_optimization_and_balanced_memory(self):
        a = args('--family', 'tiel')
        self.assertFalse(P.requested(a))
        command = ['--model', 'existing.gguf']
        P.apply_options(command, a, {})
        self.assertEqual(command, ['--model', 'existing.gguf', '--metal-optimize', '--metal-memory', 'balanced'])

    def test_explicit_flags_and_scoped_preservation(self):
        old = {'args': ['--metal-optimize', '--metal-memory', 'balanced', '--kv', 'q8_0', '--custom', 'x']}
        command = []
        P.apply_options(command, args('--family', 'tiel'), old)
        self.assertEqual(command, old['args'][:-2])
        command = []
        P.apply_options(command, args('--family', 'tiel', '--metal-memory', 'legacy', '--poly-kv', 'fp16'), old)
        self.assertEqual(command, ['--metal-optimize', '--metal-memory', 'legacy', '--kv', 'fp16'])
        command = []
        P.apply_options(command, args('--family', 'tiel', '--metal-optimize'), {})
        self.assertEqual(command, ['--metal-optimize', '--metal-memory', 'balanced'])

    def test_auto_kv_provenance(self):
        old = {'poly_auto_kv': True, 'args': ['--kv', 'q8_0'], 'args_written': ['--kv=q8_0']}
        def rerun(config, *extra):
            command = []
            P.apply_options(command, args('--family', 'tiel', *extra), config)
            return P.flag_value(command, '--kv')
        self.assertIsNone(rerun(old))
        self.assertEqual(rerun(old, '--poly-kv', 'fp16'), 'fp16')
        self.assertEqual(rerun(dict(old, args=['--kv', 'fp16'])), 'fp16')
        self.assertEqual(rerun(dict(old, poly_auto_kv=False)), 'q8_0')
        self.assertEqual(rerun(dict(old, user_args=old['args'])), 'q8_0')
        self.assertEqual(rerun(dict(old, user_args=['--kv=fp16'])), 'fp16')
        for written in (None, [], [True], 'invalid'):
            self.assertEqual(rerun(dict(old, args_written=written)), 'q8_0')

    def test_q8_header_guard_matches_engine_geometry(self):
        self.assertIsNone(P.kv_header_error([header()], 'q8_0'))
        self.assertIsNone(P.kv_header_error([], 'fp16'))
        self.assertTrue(P.kv_header_error([], 'q8_0'))
        for key, value in [('head_count_kv', 0), ('key_length', 48), ('value_length', 128),
                           ('head_count_kv', True), ('key_length', None)]:
            h = header()
            h.metadata['qwen35moe.attention.' + key] = value
            if value == 48:
                h.metadata['qwen35moe.attention.value_length'] = value
            self.assertTrue(P.kv_header_error([h], 'q8_0'))

    def test_kv_round_trip_through_setup_writer(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(M.S, 'ok'), mock.patch.object(M.S, 'say'):
            path = Path(d) / 'strata-test.json'
            original = ['--kv', 'q8_0']
            path.write_text(json.dumps({'args': original, 'args_written': original, 'poly_auto_kv': True}))

            def rerun(*extra):
                old = P.read_config(path)
                a = args('--family', 'tiel', *extra)
                cfg = {'args': []}
                P.apply_options(cfg['args'], a, old)
                M.write_poly_config(path, cfg, a, 'fixture')
                result = P.read_config(path)
                self.assertNotIn('poly_auto_kv', result)
                self.assertEqual(result['args_written'], result['args'])
                return P.flag_value(result['args'], '--kv')

            self.assertIsNone(rerun())
            path.write_text(json.dumps({'args': ['--kv=q8_0'], 'args_written': original, 'poly_auto_kv': True}))
            self.assertIsNone(rerun())
            path.write_text(json.dumps({'args': original, 'args_written': original, 'user_args': ['--kv=q8_0']}))
            self.assertEqual(rerun('--poly-kv', 'fp16'), 'fp16')
            self.assertEqual(P.read_config(path)['user_args'], ['--kv', 'fp16'])
            self.assertEqual(rerun('--poly-kv', 'q8_0'), 'q8_0')
            self.assertEqual(rerun(), 'q8_0')
            edited = P.read_config(path)
            edited['args'][-1] = 'fp16'
            path.write_text(json.dumps(edited))
            self.assertEqual(rerun(), 'fp16')
            self.assertEqual(rerun('--poly-kv', 'q8_0'), 'q8_0')

    def test_saved_opt_outs_and_explicit_overrides(self):
        old = {'args': ['--no-metal-optimize', '--metal-memory', 'legacy', '--kv', 'fp16']}
        command = []
        P.apply_options(command, args('--family', 'tiel'), old)
        self.assertEqual(command, old['args'])
        command = []
        P.apply_options(command, args('--family', 'tiel', '--metal-optimize', '--metal-memory', 'balanced',
                                      '--poly-kv', 'q8_0'), old)
        self.assertEqual(command, ['--metal-optimize', '--metal-memory', 'balanced', '--kv', 'q8_0'])
        command = []
        P.apply_options(command, args('--family', 'tiel', '--no-metal-optimize'), {'args': ['--metal-optimize']})
        self.assertEqual(command, ['--no-metal-optimize', '--metal-memory', 'balanced'])
        for argv, enabled in ((['--metal-optimize', '--no-metal-optimize'], False),
                              (['--no-metal-optimize', '--metal-optimize'], True)):
            self.assertEqual(args('--family', 'tiel', *argv).metal_optimize, enabled)
            command = []
            P.apply_options(command, args('--family', 'tiel'), {'args': argv})
            self.assertEqual(command[0], '--metal-optimize' if enabled else '--no-metal-optimize')

    def test_non_poly_and_unsupported_q8_rejected_before_setup(self):
        for argv in (['--family', 'qwen', '--metal-optimize'],
                     ['--family', 'qwen', '--no-metal-optimize'],
                     ['--family', 'lfm25', '--poly-kv', 'q8_0'],
                     ['--metal-memory', 'balanced']):
            with self.subTest(argv=argv), mock.patch.object(M.S, 'data_folder', side_effect=AssertionError('side effect')):
                with self.assertRaises(SystemExit) as ex:
                    M.main(argv)
                self.assertEqual(ex.exception.code, 2)
        for family in P.Q8_FAMILIES:
            P.validate(args('--family', family, '--poly-kv', 'q8_0'), M.MAC_POLY_FAMILIES)
        P.validate(args('--family', 'lfm25', '--poly-kv', 'fp16'), M.MAC_POLY_FAMILIES)

    def test_broken_existing_config_is_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'cfg.json'
            self.assertEqual(P.read_config(p), {})
            p.write_text('[]')
            self.assertEqual(P.read_config(p), {})
            p.write_text(json.dumps({'args': ['--metal-optimize']}))
            self.assertEqual(P.read_config(p)['args'], ['--metal-optimize'])

    def test_actual_setup_defaults_and_estimate_policy(self):
        captured = []
        original_apply = P.apply_options
        def apply(command, a, old):
            original_apply(command, a, {})
            captured.append(command.copy())
        with mock.patch.object(P, 'apply_options', side_effect=apply), \
                mock.patch.object(P, 'read_headers', return_value=([header()], None)), \
                mock.patch.object(P, 'estimate', wraps=P.estimate) as estimate:
            H.SmallerModelSetup('test_existing_files_keep_shared_server_features').test_existing_files_keep_shared_server_features()
        self.assertTrue(captured)
        for command in captured:
            self.assertIn('--metal-optimize', command)
            self.assertEqual(P.flag_value(command, '--metal-memory'), 'balanced')
            self.assertIsNone(P.flag_value(command, '--kv'))
        self.assertTrue(estimate.call_args_list)
        for call in estimate.call_args_list:
            self.assertEqual(call.kwargs['memory'], 'balanced')
            self.assertEqual(call.kwargs['kv'], 'auto')

    def test_actual_setup_forwards_options(self):
        # Reuse the no-download installer harness over every poly family, with legal options.
        original = M.main
        captured = []
        def run(argv):
            family = argv[argv.index('--family') + 1]
            kv = 'q8_0' if family in P.Q8_FAMILIES else 'fp16'
            extra = ['--metal-optimize', '--metal-memory', 'balanced', '--poly-kv', kv]
            return original(argv + extra)
        original_apply = P.apply_options
        def apply(command, a, old):
            original_apply(command, a, old)
            captured.append(command.copy())
        with mock.patch.object(M, 'main', side_effect=run), mock.patch.object(P, 'apply_options', side_effect=apply), \
                mock.patch.object(P, 'read_headers', return_value=([header()], None)):
            H.SmallerModelSetup('test_existing_files_keep_shared_server_features').test_existing_files_keep_shared_server_features()
        self.assertTrue(captured)
        for command in captured:
            self.assertIn('--metal-optimize', command)
            self.assertEqual(P.flag_value(command, '--metal-memory'), 'balanced')
            self.assertIn(P.flag_value(command, '--kv'), ('fp16', 'q8_0'))
        self.assertTrue(any(P.flag_value(command, '--kv') == 'q8_0' for command in captured))


def inkling_header(arch='inkling2_loop', *, key_length=128, value_length=None, heads=None):
    vlen = key_length if value_length is None else value_length
    pattern24 = [i % 6 != 5 for i in range(24)]
    if arch == 'inkling2':
        # Unsloth top-level inkling2: block_count=48 visits, expanded pattern of 48 entries
        pattern = pattern24[:6] + pattern24[6:18] * 3 + pattern24[18:]
        meta = {
            'general.architecture': 'inkling2',
            'inkling2.block_count': 48,
            'inkling2.attention.head_count_kv': [8] * 48 if heads is None else heads,
            'inkling2.attention.key_length': key_length,
            'inkling2.attention.value_length': vlen,
            'inkling2.attention.sliding_window': 1024,
            'inkling2.attention.sliding_window_pattern': pattern,
            'inkling2.loop.core_start': 6,
            'inkling2.loop.core_end': 18,
            'inkling2.num_loops': 3,
        }
    else:
        meta = {
            'general.architecture': 'inkling2_loop',
            'inkling2_loop.block_count': 24,
            'inkling2_loop.attention.head_count_kv': [8] * 24 if heads is None else heads,
            'inkling2_loop.attention.key_length': key_length,
            'inkling2_loop.attention.value_length': vlen,
            'inkling2_loop.attention.sliding_window': 1024,
            'inkling2_loop.attention.sliding_window_pattern': pattern24,
            'inkling2_loop.loop.start': 6,
            'inkling2_loop.loop.end': 18,
            'inkling2_loop.loop.count': 3,
        }
    return SimpleNamespace(metadata=meta, tensors=[])


def qwen4_header():
    meta = {
        'general.architecture': 'qwen4exp',
        'qwen4exp.block_count': 41,
        'qwen4exp.nextn_predict_layers': 1,
        'qwen4exp.embedding_length': 2048,
        'qwen4exp.attention.indexer.head_count': 4,
        'qwen4exp.attention.indexer.key_length': 128,
        'qwen4exp.attention.head_count_kv': 2,
        'qwen4exp.attention.key_length': 256,
        'qwen4exp.attention.value_length': 256,
        'qwen4exp.ssm.state_size': 128,
        'qwen4exp.ssm.group_count': 16,
        'qwen4exp.ssm.time_step_rank': 32,
        'qwen4exp.ssm.inner_size': 4096,
    }
    names = [
        f'blk.{i}.attn_k.weight' if i % 4 == 3 or i == 40 else f'blk.{i}.attn_qkv_gate.weight'
        for i in range(41)
    ]
    names.append('blk.40.nextn.eh_proj.weight')
    names.append('per_layer_token_embd.weight')
    return SimpleNamespace(metadata=meta, tensors=[SimpleNamespace(name=n) for n in names])


class Estimates(unittest.TestCase):
    def test_inkling_visits_and_sliding_cache(self):
        for arch in ('inkling2_loop', 'inkling2'):
            h = inkling_header(arch)
            h.metadata[arch + '.shortconv.l_cache'] = 4
            h.metadata[arch + '.embedding_length'] = 2048
            e = P.estimate([h], 32768, kv='auto', memory='balanced', parallel=2)
            self.assertEqual(e['kv_format'], 'fp16')
            self.assertEqual(e['attention_layers'], 48)
            self.assertEqual(e['sliding_layers'], 40)
            self.assertEqual(e['kv_initial_bytes'], (40 * 2048 + 8 * 4096) * 4096 * 3)
            self.assertEqual(e['kv_max_bytes'], (40 * 2048 + 8 * 32768) * 4096 * 3)
            self.assertEqual(e['recurrent_bytes'], 48 * 3 * (2 * 8 * 128 + 2 * 2048) * 4 * 3)
            lines = []
            P.report(e, lines.append)
            self.assertIn('40 sliding-window visits out of 48', ' '.join(lines))

    def test_inkling_quantized_rows_and_short_context(self):
        h = inkling_header(heads=8)
        e = P.estimate([h], 8192, kv='q8_0', parallel=4, prompt_batch=512)
        self.assertEqual(e['sequence_count'], 1)
        self.assertEqual(e['kv_initial_bytes'], (40 * 1536 + 8 * 8192) * 2176)
        self.assertEqual(P.estimate([h], 512)['kv_max_bytes'], 48 * 512 * 4096)

    def test_inkling_rejects_inconsistent_visits_and_missing_geometry(self):
        h = inkling_header('inkling2')
        h.metadata['inkling2.attention.sliding_window_pattern'][18] = False
        for bad in (h, inkling_header(heads=[8] * 23 + [4]), inkling_header(value_length=64)):
            self.assertIsNone(P.estimate([bad], 8192)['kv_max_bytes'])
        self.assertIsNone(P.estimate([inkling_header()], 8192, prompt_batch=0)['kv_max_bytes'])

    def test_qwen4_index_and_ple_with_embedded_mtp(self):
        h = qwen4_header()
        auto = P.estimate([h], 16384, kv='auto', memory='balanced')
        self.assertEqual(auto['kv_format'], 'fp16')
        self.assertTrue(auto['draft_enabled'])
        self.assertEqual(auto['kv_initial_bytes'], 11 * 2048 * 4096)
        self.assertEqual(auto['kv_max_bytes'], 11 * 2048 * 16384)
        self.assertEqual(auto['index_initial_bytes'], 11 * 1024 * 4096)
        self.assertEqual(auto['index_max_bytes'], 11 * 1024 * 16384)
        self.assertEqual(auto['recurrent_bytes'], (30 * (3 * 8192 + 32 * 128 * 128) + 9 * 8192 + 2) * 4)
        lines = []
        P.report(auto, lines.append)
        self.assertIn('additional QSA index', lines[1])

    def test_qwen4_no_draft_and_incomplete_shards(self):
        h = qwen4_header()
        h.tensors = [t for t in h.tensors if not t.name.startswith('blk.40.')]
        self.assertIsNone(P.estimate([h], 8192, draft=True)['kv_max_bytes'])
        e = P.estimate([h], 8192, kv='q8_0', draft=False, parallel=2)
        self.assertEqual(e['kv_initial_bytes'], 10 * 1088 * 8192 * 3)
        self.assertEqual(e['index_max_bytes'], 10 * 1024 * 8192 * 3)
        del h.metadata['qwen4exp.attention.indexer.key_length']
        self.assertIsNone(P.estimate([h], 8192, draft=False)['kv_max_bytes'])


    def test_auto_format_uses_geometry_and_unknown_stays_unknown(self):
        h = header()
        auto = P.estimate([h], 256000, kv='auto', memory='balanced')
        explicit = P.estimate([h], 256000, kv='q8_0', memory='balanced')
        self.assertEqual(auto, explicit)
        h.metadata['qwen35moe.attention.key_length'] = 48
        h.metadata['qwen35moe.attention.value_length'] = 48
        self.assertEqual(P.estimate([h], 8192, kv='auto')['kv_format'], 'fp16')
        del h.metadata['qwen35moe.attention.key_length']
        unknown = P.estimate([h], 8192, kv='auto')
        self.assertIsNone(unknown['kv_max_bytes'])
        self.assertNotIn('kv_format', unknown)
        self.assertIsNone(P.estimate([], 8192, kv='auto')['kv_initial_bytes'])

    def test_tiel_256k_includes_draft_and_balanced_initial(self):
        legacy = P.estimate([header()], 256000)
        self.assertEqual(legacy['kv_max_bytes'], 5767168000)
        self.assertEqual(legacy['kv_initial_bytes'], legacy['kv_max_bytes'])
        self.assertEqual(legacy['attention_layers'], 11)
        self.assertTrue(legacy['draft_enabled'])
        balanced = P.estimate([header()], 256000, memory='balanced')
        self.assertEqual(balanced['kv_initial_bytes'], 11 * 2048 * 4096)
        self.assertEqual(balanced['kv_max_bytes'], legacy['kv_max_bytes'])
        self.assertEqual(P.estimate([header()], 1024, memory='balanced')['kv_initial_bytes'], 11 * 2048 * 1024)

    def test_q8_and_parallel_base_slot(self):
        estimate = P.estimate([header()], 8192, kv='q8_0', parallel=3)
        self.assertEqual(estimate['sequence_count'], 4)
        self.assertEqual(estimate['kv_max_bytes'], 11 * (2 * 2 * (256 + 8 * 2)) * 8192 * 4)
        self.assertEqual(P.estimate([header()], 8192, batch=2)['sequence_count'], 3)
        self.assertEqual(P.estimate([header()], 8192, parallel=1)['sequence_count'], 1)

    def test_disabled_missing_and_separate_draft(self):
        self.assertEqual(P.estimate([header()], 8192, draft=False)['attention_layers'], 10)
        plain = header(False)
        self.assertFalse(P.estimate([plain], 8192)['draft_enabled'])
        draft = header()
        draft.tensors = [t for t in draft.tensors if t.name.startswith('blk.40.')]
        self.assertEqual(P.estimate([plain, draft], 8192)['attention_layers'], 11)

    def test_recurrent_state_is_separate_from_unknown_working_memory(self):
        e = P.estimate([header()], 8192, parallel=2)
        self.assertEqual(e['recurrent_bytes'], 30 * (3 * (2 * 16 * 128 + 4096) + 32 * 128 * 128) * 4 * 3)
        self.assertIsNone(e['working_bytes'])
        h = header()
        del h.metadata['qwen35moe.ssm.state_size']
        self.assertIsNone(P.estimate([h], 8192)['recurrent_bytes'])

    def test_missing_geometry_and_unsupported_architecture_are_unknown(self):
        for h in (SimpleNamespace(metadata={'general.architecture': 'gemma4'}, tensors=[]),
                  SimpleNamespace(metadata={'general.architecture': 'qwen35moe'}, tensors=[])):
            self.assertIsNone(P.estimate([h], 8192)['kv_max_bytes'])
        h = header()
        h.tensors.pop(0)
        self.assertIsNone(P.estimate([h], 8192)['kv_max_bytes'])
        self.assertIsNone(P.estimate([], 8192)['kv_max_bytes'])
        self.assertIsNone(P.estimate([header()], 8192, parallel='invalid')['kv_max_bytes'])
        lines = []
        P.report(P.estimate([], 8192), lines.append)
        self.assertIn('initially unknown', lines[0])
        self.assertIn('not a total memory requirement', lines[-1])

    def test_bad_gguf_is_unknown_without_download(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'tiny.gguf'
            p.write_bytes(b'bad')
            headers, why = P.read_headers([p])
            self.assertEqual(headers, [])
            self.assertIn('unavailable', why)


if __name__ == '__main__':
    unittest.main()
