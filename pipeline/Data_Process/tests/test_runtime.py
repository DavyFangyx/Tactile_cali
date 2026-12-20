import unittest
from unittest.mock import patch
from types import SimpleNamespace
from Data_Process.common.runtime import find_idle_cuda_devices


class ComputeResources(unittest.TestCase):
    def test_resident_process_excluded_even_when_utilization_zero(self):
        replies = [SimpleNamespace(stdout='0, 44000, 46000, 0\n1, 44000, 46000, 0\n'),
                   SimpleNamespace(stdout='GPU-busy\n'),
                   SimpleNamespace(stdout='0, GPU-busy\n1, GPU-free\n')]
        with patch('Data_Process.common.runtime.subprocess.run', side_effect=replies):
            self.assertEqual(find_idle_cuda_devices(12,20), ['cuda:1'])
