"""Offline regression tests for shared range validation and isolated journals."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from olmoe_range_common import fetch_artifact


class RangeJournalTests(unittest.TestCase):
    def fake_response(self,command,**_):
        target=Path(command[command.index('--output')+1])
        header=Path(command[command.index('--dump-header')+1])
        requested=command[command.index('--range')+1]
        target.write_bytes(b'ok')
        header.write_text('HTTP/1.1 206 Partial Content\r\nContent-Range: bytes '+requested+'/1000\r\n')

    def test_parallel_journals_do_not_overwrite_each_other_and_default_remains(self):
        base=Path(__file__).resolve().parents[1]/'target'
        base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='mesh-range-test-',dir=base) as directory:
            root=Path(directory).resolve()
            self.assertEqual(root.parent,base.resolve())
            def fetch(i):
                records=[]
                body=fetch_artifact(root,records,'fixture',f'part-{i}.bin',100+i*2,2,
                    record_filename=f'part-{i}.download.json')
                return body,records
            with patch('olmoe_range_common.subprocess.run',side_effect=self.fake_response):
                with ThreadPoolExecutor(max_workers=3) as pool:
                    results=list(pool.map(fetch,range(3)))
                self.assertFalse((root/'downloads.json').exists())
                for i,(body,records) in enumerate(results):
                    self.assertEqual(body,b'ok')
                    self.assertEqual(json.loads((root/f'part-{i}.download.json').read_text()),records)
                    self.assertEqual(records[0]['file'],f'part-{i}.bin')
                records=[]
                fetch_artifact(root,records,'fixture','default.bin',110,2)
                self.assertEqual(json.loads((root/'downloads.json').read_text()),records)

    def test_bad_range_response_and_noncanonical_journal_reject_before_record(self):
        base=Path(__file__).resolve().parents[1]/'target'
        base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='mesh-range-test-',dir=base) as directory:
            root=Path(directory).resolve()
            self.assertEqual(root.parent,base.resolve())
            def wrong(command,**kwargs):
                self.fake_response(command,**kwargs)
                Path(command[command.index('--dump-header')+1]).write_text('HTTP/1.1 200 OK\r\n')
            records=[]
            with patch('olmoe_range_common.subprocess.run',side_effect=wrong):
                with self.assertRaises(ValueError): fetch_artifact(root,records,'fixture','bad.bin',100,2)
            self.assertEqual(records,[])
            self.assertFalse((root/'downloads.json').exists())
            with patch('olmoe_range_common.subprocess.run') as invoke:
                with self.assertRaises(ValueError):
                    fetch_artifact(root,records,'fixture','bad.bin',100,2,record_filename='../outside.json')
                invoke.assert_not_called()


if __name__=='__main__': unittest.main()
