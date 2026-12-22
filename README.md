# Audio-Visual Emotion Recognition

This project trains and evaluates a model that classifies four emotions—angry, happy, neutral, and sad—from speech and video features. Separate auxiliary models predict activation and valence. The implementation uses model-level fusion of audio and visual CNN features and evaluates with six-fold cross-validation.

## Data

The original experiments used 7,756 utterances from 12 speakers across six dyadic sessions. The repository does not include the underlying dataset or the precomputed unimodal feature dataframes; obtain and prepare those inputs separately, following the dataset's terms and the expectations of the scripts.

## Setup

Python dependencies are listed in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

## Workflow

1. Prepare the audio and visual feature dataframes expected by the project.
2. Run `create_multimodal_dataframe.py` to align samples available in both modalities and prepare the fused dataframe.
3. Use `prep-training-evaluation_speaker_audiovisual.py` for preprocessing, training, and evaluation.

The scripts may require local dataset paths or configuration to be adjusted before running; inspect their input settings before starting a run.

## Repository layout

```text
create_multimodal_dataframe.py                    Prepare aligned multimodal data
prep-training-evaluation_speaker_audiovisual.py   Train and evaluate the model
images/                                            Architecture and evaluation figures
requirements.txt                                   Python dependencies
```

## Results

The figures in `images/` show the model architecture and averaged confusion matrices for emotion, activation, and valence. They describe the original six-fold evaluation; results may differ when data or settings change.