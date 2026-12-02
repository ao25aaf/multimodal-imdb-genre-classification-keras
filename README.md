# Poster CNN vs overview BiLSTM for IMDb genre classification

This repository compares two separate Keras models on the same multi-label genre task: a residual CNN that sees only the movie poster, and a bidirectional LSTM that sees only the plot overview.

## Problem

A film can carry more than one genre at the same time, so the task is multi-label classification over 25 genres. Each model outputs 25 independent probabilities with a sigmoid unit and is trained with binary cross-entropy.

The notebook asks how much genre signal is available from the poster alone, and how much is available from the overview alone. Each network receives one of those inputs. The written report treats a joint model as future work.

## Data

The dataset is not stored in this repository. The notebook reads it from Google Drive at `MyDrive/Multimodal_IMDB_dataset/`:

- `IMDB_overview_genres.csv`, with an `Id`, a text `Genre` field, an `Overview`, and 25 binary genre columns
- `Images/<Id>.jpg`, one JPEG poster per film

The genre columns, as shown on the axis of `Images/Image_7.png`, are Action, Adventure, Animation, Biography, Comedy, Crime, Documentary, Drama, Family, Fantasy, History, Horror, Music, Musical, Mystery, N/A, News, Reality-TV, Romance, Sci-Fi, Short, Sport, Thriller, War, and Western.

`sklearn.model_selection.train_test_split` holds out 20 percent of the rows (`test_size=0.2`) with no `random_state`. That held-out split is passed to `fit` as `validation_data`, and the same rows are used for the example predictions and the frequency charts. The chart titles call this split the test set. There is no third split left untouched by checkpoint selection.

Poster pipeline:

- decode JPEG, cast to `float32`, resize to 64 by 64
- training augmentation only: random left-right flip, brightness jitter of 0.1, contrast in [0.9, 1.1], saturation in [0.9, 1.1]
- batch size 64, with shuffle, cache, and prefetch

Overview pipeline:

- `TextVectorization` with a 10,000 token vocabulary, integer output, and sequence length 200
- vocabulary adapted on the training overviews only
- batch size 32, with shuffle and prefetch

## Models and how they are compared

Both models are defined, compiled, trained, checkpointed, and reloaded independently. Checkpoints keep the weights with the lowest validation loss (`save_best_only=True`, weights only). Example predictions use those reloaded weights.

### Poster CNN

`ResidualBlock` is a custom layer. The main path is a 3 by 3 convolution with ReLU, dropout, a 3 by 3 convolution with no activation, and dropout. The skip path is a 1 by 1 convolution. The paths are added and passed through ReLU.

`build_cnn` stacks that block as follows. The printed summary reports 658,873 trainable parameters.

| Layer | Role |
| --- | --- |
| Input | 64 by 64 RGB poster |
| StemConv | 3 by 3 convolution, 32 filters, ReLU |
| Block1, Pool1 | 32 filters, dropout 0.2, then 2 by 2 max pool |
| Block2, Pool2 | 64 filters, dropout 0.2, then 2 by 2 max pool |
| Block3, Pool3 | 128 filters, dropout 0.2, then 2 by 2 max pool |
| Block4 | 128 filters, dropout 0.2, no pool |
| GAP | global average pooling to 128 units |
| Dense1, DropDense | 256 ReLU units, dropout 0.5 |
| Output | 25 sigmoid units |

Compiled with Adam at learning rate `1e-4`, binary cross-entropy, and Keras `Precision` and `Recall`. Trained for 50 epochs.

### Overview BiLSTM

A `Sequential` model:

1. the text vectorizer above
2. an embedding of dimension 265 with `mask_zero=True`
3. bidirectional LSTM, 256 units, dropout 0.5, recurrent dropout 0.2, sequences returned
4. bidirectional LSTM, 128 units, dropout 0.5, recurrent dropout 0.2
5. dense layer, 128 ReLU units
6. dropout 0.8
7. dense output, 25 sigmoid units

Compiled with default Adam, binary cross-entropy, and `accuracy`. Trained for 20 epochs. The saved `summary()` was printed before the model was built, so this repository does not record a parameter count for the BiLSTM.

### Comparison

The shared selection metric is validation loss, because both losses are binary cross-entropy. The headline scores are not interchangeable. CNN precision and recall count label decisions from `Precision()` and `Recall()`. BiLSTM accuracy is Keras accuracy on 25 sigmoid outputs, so a correct decision on an absent genre counts as well as a correct decision on a present genre.

The same five validation films (indices 0, 10, 25, 50, and 100) are scored by each model on its own input, after the best checkpoints are loaded. For each film the notebook prints the top three genres by probability and counts how many of those three are in the ground-truth set. A second check, also on the reloaded checkpoints, thresholds every genre probability at 0.5 and compares predicted genre counts with the counts in the held-out split (`Images/Image_9.png`).

## Key results

Figures below are copied from the saved notebook outputs of this one Colab run. The split has no seed, so a fresh run will not reproduce them. No metric below was recomputed outside those outputs.

### Training curves

CNN, best checkpoint at epoch 46 (callback validation loss 0.24233). The epoch log, printed to 4 decimal places, is:

| Epoch | loss | precision | recall | val_loss | val_precision | val_recall |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.6604 | 0.1885 | 0.3252 | 0.4044 | 0.5183 | 0.2465 |
| 46 | 0.2232 | 0.6336 | 0.2776 | 0.2423 | 0.5873 | 0.2251 |
| 50 | 0.2220 | 0.6373 | 0.2859 | 0.2442 | 0.6038 | 0.2415 |

Validation loss does not improve after epoch 46. At that checkpoint, validation precision is 0.5873 and validation recall is 0.2251. Training loss and validation loss stay close through epoch 50 (`Images/Image_10.png`).

BiLSTM, best checkpoint at epoch 6 (callback validation loss 0.20487). The epoch log is:

| Epoch | loss | accuracy | val_loss | val_accuracy |
| --- | --- | --- | --- | --- |
| 1 | 0.3538 | 0.1903 | 0.2385 | 0.2024 |
| 6 | 0.1997 | 0.4030 | 0.2049 | 0.3660 |
| 20 | 0.0996 | 0.5660 | 0.3128 | 0.3897 |

After epoch 6 the training loss keeps falling, from 0.1997 to 0.0996, while the validation loss rises from 0.2049 to 0.3128. Training accuracy ends at 0.5660 and validation accuracy ends at 0.3897 (`Images/Image_1.png`).

### Top 3 genres on five films

Hits are how many of the three highest probabilities are present in the ground-truth label set. Probabilities are the three-decimal values printed in the notebook.

| Film index | Ground truth | CNN top 3 | LSTM top 3 | CNN hits | LSTM hits |
| --- | --- | --- | --- | --- | --- |
| 0 | Comedy, Drama, Romance | Drama (0.647), Romance (0.356), Comedy (0.342) | Drama (0.647), Comedy (0.632), Romance (0.555) | 3/3 | 3/3 |
| 10 | Adventure, Comedy, Family | Drama (0.631), Comedy (0.332), Romance (0.298) | Drama (0.540), Action (0.323), Comedy (0.279) | 1/3 | 1/3 |
| 25 | Comedy, Drama, Sport | Comedy (0.584), Drama (0.499), Romance (0.371) | Drama (0.581), Comedy (0.579), Romance (0.419) | 2/3 | 2/3 |
| 50 | Comedy | Drama (0.625), Comedy (0.306), Romance (0.276) | Drama (0.773), Comedy (0.553), Romance (0.342) | 1/3 | 1/3 |
| 100 | Mystery, Thriller | Drama (0.581), Horror (0.356), Thriller (0.306) | Drama (0.627), Crime (0.446), Comedy (0.351) | 1/3 | 0/3 |

On these five films the CNN hit counts are 3, 1, 2, 1, 1 and the BiLSTM hit counts are 3, 1, 2, 1, 0 (`Images/Image_8.png`). Drama is the top CNN genre on four films and the top BiLSTM genre on all five. Film 100 is the only row where the hit counts differ.

`Images/Image_7.png` shows the held-out genre counts, with Drama and Comedy far above the other genres. `Images/Image_9.png` compares those counts with predictions thresholded at 0.5. Both models put a large share of their positive predictions on Drama, and many rarer genres are rarely selected. The notebook does not print the bar heights as text, so exact class counts are not listed here.

## Repository structure

```text
.
├── Images
│   ├── Image_1.png    BiLSTM training and validation accuracy and loss
│   ├── Image_2.png    validation film 0 poster
│   ├── Image_3.png    validation film 10 poster
│   ├── Image_4.png    validation film 25 poster
│   ├── Image_5.png    validation film 50 poster
│   ├── Image_6.png    validation film 100 poster
│   ├── Image_7.png    held-out genre counts
│   ├── Image_8.png    CNN vs BiLSTM top-3 hits on the five films
│   ├── Image_9.png    held-out counts vs predictions at threshold 0.5
│   └── Image_10.png   CNN training and validation precision, recall, and loss
├── Notebook
│   └── Multimodal_IMDb_Genre_Classification_with_Keras.ipynb
├── Report
│   └── multimodal-imdb-genre-classification-keras.pdf
├── README.md
└── requirements.txt
```

The notebook stores the training logs, the model summaries, and the five-film predictions. The PDF is the written discussion of those same runs.

## How to run

The notebook is a Google Colab notebook. It mounts Drive, copies posters to `/tmp`, and reads:

- `/content/drive/MyDrive/Multimodal_IMDB_dataset/IMDB_overview_genres.csv`
- `/content/drive/MyDrive/Multimodal_IMDB_dataset/Images/<Id>.jpg`

`requirements.txt` lists `tensorflow`, `keras`, `numpy`, `pandas`, `matplotlib`, and `scikit-learn`, with no version pins. The saved run used a Colab GPU runtime (notebook metadata: T4).

1. Place `Multimodal_IMDB_dataset` in Google Drive under `MyDrive`, with the CSV and `Images` folder above.
2. Open `Notebook/Multimodal_IMDb_Genre_Classification_with_Keras.ipynb` in Colab and select a GPU runtime.
3. If anything is missing, install the dependency file: `pip install -r requirements.txt`.
4. Run all cells and approve the Drive mount when Colab asks.
5. The CNN cell trains for 50 epochs. The BiLSTM cell trains for 20 epochs. In the saved log, BiLSTM epoch times run from 333 to 363 seconds.
6. Best weights are written to `/content/checkpoint_cnn.weights.h5` and `/content/checkpoint_lstm.weights.h5`, then loaded again before the example cells.

Cells import `google.colab` and use the Drive paths above. Running the notebook outside Colab requires those paths to be changed first. Because `train_test_split` is unseeded, metrics from a new run will differ from the tables in this README.
