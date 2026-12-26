import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tools.iteration_profile import main, recent


def line(iteration, pid=123, **fields):
    row = dict(iteration=iteration, pid=pid, num_envs=4, rollout=128, wall_elapsed_s=3.,
               sample_s=2., update_s=1., layout_build_s=0., **fields)
    return (json.dumps(row) + "\n").encode()


class TestIterationProfile(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "metrics.jsonl"

    def run_cli(self, path, *args):
        with redirect_stdout(io.StringIO()) as output:
            main([str(path), *args])
        return output.getvalue()

    def test_full_duration_counts_toward_previous_row_only(self):
        self.path.write_bytes(line(10) + line(11, previous_iteration_s=999, sample_camera_s=.25)
                              + line(12, previous_iteration_s=5, torch_peak_mib=456))
        result = self.run_cli(self.path.parent, "--last", "2")
        self.assertIn("#11..#12  128 steps/s  profiled 1/2", result)
        self.assertIn("1 full, 1 through update only", result)
        self.assertIn("wall 2 4.0000 4.9000", " ".join(result.split()))
        self.assertIn("post_update_s 1 2.0000", " ".join(result.split()))
        self.assertIn("sample_camera_s 1 0.2500", " ".join(result.split()))
        self.assertIn("Torch allocated peak 456.0 MiB", result)

    def test_truncated_tail_across_blocks_and_pid_change(self):
        self.path.write_bytes(line(9, pid=456) + line(10, padding="x" * 70000)
                              + line(11) + b'{"iteration":12,"message":"\xe4')
        self.assertEqual([r["iteration"] for r in recent(self.path, 100)], [10, 11])

    def test_only_logged_kl_stops_in_active_ppo_iterations(self):
        self.path.write_bytes(line(10, ppo_samples=0, ppo_kl_stop=False, ppo_epochs=0)
                              + line(11, ppo_samples=4, ppo_kl_stop=True, ppo_epochs=1, ppo_approx_kl=.16)
                              + line(12, ppo_samples=4, ppo_kl_stop=False, ppo_epochs=3, ppo_approx_kl=.01)
                              + line(13, ppo_samples=4))
        result = self.run_cli(self.path)
        self.assertIn("PPO KL stops 1/2 (50.0%)", result)
        self.assertIn("PPO applied epochs median 2 (n=2)", result)
        self.assertIn("PPO last replay KL median 0.085 (n=2)", result)

    def test_legacy_log_without_profiles_and_iteration_gap(self):
        self.path.write_bytes(line(10) + line(31, device_update_used_mib=20))
        result = self.run_cli(self.path)
        self.assertIn("#31..#31  171 steps/s  profiled 0/1", result)
        self.assertNotIn("sample_camera_s", result)
        self.assertIn("Device sampled peak 20.0 MiB", result)
