import argparse
import json
from pathlib import Path


root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description='Build the standalone Ink Relay page.')
parser.add_argument('--check', action='store_true', help='Exit with an error if index.html is out of date.')
options = parser.parse_args()

template = (root / 'index.template.html').read_text(encoding='utf-8')
model = json.loads((root / 'ink-net.json').read_text(encoding='utf-8'))
weights = json.dumps({key: model[key] for key in ('labels', 'weights')}, separators=(',', ':'))
if template.count('__INK_MODEL__') != 1:
    raise SystemExit('Expected one model placeholder in the HTML template.')

html = template.replace('__INK_MODEL__', weights)
output = root / 'index.html'
if options.check:
    if html != output.read_text(encoding='utf-8'):
        raise SystemExit('index.html is out of date. Run python build.py.')
    print('index.html matches the template and model.')
else:
    output.write_bytes(html.encode('utf-8'))
