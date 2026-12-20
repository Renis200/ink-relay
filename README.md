# Ink Relay

Ink Relay is a browser drawing game with live guesses across 32 categories. Match six prompts in timed mode to earn speed and streak bonuses, or try your own sketches in Free Draw. Recognition works offline. Drawings stay on your device and your personal best is stored by your browser.

[Play Ink Relay](https://renis200.github.io/ink-relay/)

## Run locally

Download the repository and open `index.html` in a modern browser. It contains the game and trained model in a single file. No server, dependency installation, or API key is needed to play.

## Source and build

- `index.template.html` contains the interface, drawing controls, game rules, and browser inference code.
- `ink-net.json` contains the independently trained weights, labels, and held-out evaluation results.
- `train_model.py` downloads the sample subsets and trains the convolutional model.
- `build.py` embeds the released model in `index.html`.

Rebuild the standalone page with Python 3.10 or newer:

```sh
python build.py
python build.py --check
```

To train new weights with the same two stages:

```sh
python -m pip install -r requirements.txt
python train_model.py --epochs 7
python train_model.py --epochs 3 --refine-trees
python build.py
```

Training downloads bitmap subsets into `.training/` and adds procedurally generated heart and rounded-tree examples. The released model had 83.9% top-1 and 93.9% top-3 accuracy on a held-out set of 9,896 bitmap sketches. Results vary with drawing style and overlapping objects.

## Data attribution

The model uses processed subsets of the [Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset), made available by Google under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository contains the model and training code. The training script retrieves the original dataset subsets from Google.
