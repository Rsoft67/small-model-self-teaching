"""Download the requests (MASSIVE 1.1, English) and the model (SmolLM2-135M) into data/."""
import io
import tarfile
import urllib.request
from pathlib import Path

MASSIVE = 'https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz'
MODEL = 'https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/'
KEEP = {'en-US.jsonl', 'LICENSE', 'NOTICE.md'}

if __name__ == '__main__':
    d = Path('data')
    d.mkdir(exist_ok=True)
    for f in ('model.safetensors', 'tokenizer.json'):
        urllib.request.urlretrieve(MODEL + f, d / f)
    with tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(MASSIVE).read())) as t:
        for m in t:
            if m.isfile() and Path(m.name).name in KEEP:
                (d / Path(m.name).name).write_bytes(t.extractfile(m).read())
