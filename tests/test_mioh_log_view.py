"""The log tab's short form drops routine ROI Refine and detection lines and keeps the rest."""
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'packaging/macOS/standalone/MiohApp.swift'


@unittest.skipUnless(sys.platform == 'darwin' and shutil.which('swiftc'), 'Swift required')
class SimpleLogTests(unittest.TestCase):
    def test_routine_lines_leave_and_problems_stay(self):
        source = APP.read_text()
        function = re.search(r'func miohSimpleLog\(.*?\n}\n', source, re.S).group(0)
        body = function + r'''
let log = """
動画情報: 1920x1080
roi-refine: aligned bf16 MLX VAE decode enabled
ROI Refine: 137-frame scene ok 170.0
ROI Refine: server lost (exit); restart 1, this scene kept BasicVSR++
Detection: 3 boxes
Swift native detection model: rfdetr
進捗:  5%

"""
let simple = miohSimpleLog(log)
precondition(simple == """
動画情報: 1920x1080
ROI Refine: server lost (exit); restart 1, this scene kept BasicVSR++
進捗:  5%

""", simple)
precondition(miohSimpleLog("") == "")
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'main.swift'
            path.write_text('import Foundation\n' + body)
            result = subprocess.run(['swiftc', str(path), '-o', str(Path(directory) / 'main')], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            subprocess.run([str(Path(directory) / 'main')], check=True)

    def test_the_switch_is_on_the_log_tab_and_short_by_default(self):
        source = APP.read_text()
        self.assertIn('@AppStorage("mioh.detailedLogTab") private var detailedLogTab = false', source)
        tab = source[source.index('private var logTab: some View'):source.index('private var activeLogText')]
        self.assertIn('Text("簡易ログ").tag(false)', tab)
        self.assertIn('Text("詳細ログ").tag(true)', tab)
        self.assertIn('visibleLogText', tab)


if __name__ == '__main__':
    unittest.main()
