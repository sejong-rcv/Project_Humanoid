"""Native serialization check without starting any DDS participant."""
import json
from pathlib import Path
import subprocess
import unittest

ROOT=Path(__file__).resolve().parents[1]
class NativeFeedTests(unittest.TestCase):
    @unittest.skipUnless(
        (ROOT / 'artifacts/tow3_dds_runtime/tow3_masterarm_feed').is_file(),
        'optional native TOW3 feed artifact is not included in igris_core',
    )
    def test_native_sample_roundtrip_has_actual_masterarm_fields(self):
        result=subprocess.run([str(ROOT/'artifacts/tow3_dds_runtime/tow3_masterarm_feed'),'--self-test'],capture_output=True,text=True,check=True)
        sample=json.loads(result.stdout)
        self.assertEqual(sample['stream'],'tow3_masterarmstate')
        self.assertEqual(sample['source_header']['sequence'],42)
        self.assertEqual(len(sample['data']['joint_state']),31)
        self.assertEqual(sample['data']['joint_state'][15]['q'],.125)
        self.assertEqual(sample['data']['motor_state'][15]['temperature'],24)
        self.assertEqual(sample['data']['joy_state']['buttons'],[0,1])
        self.assertNotIn('command',sample['data'])
        self.assertNotIn('ChannelFactory',result.stderr)

if __name__=='__main__':unittest.main()
