"""Validate organizer-supplied competition inputs without silently sampling."""
from pathlib import Path
import pandas as pd

ID = 'Unnamed: 0'


def load_competition_data(data_dir='data', debug_rows=None):
    directory = Path(data_dir)
    paths = [directory / f for f in ('X_train.csv', 'X_test.csv', 'y_train.csv')]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing organizer inputs: ' + ', '.join(missing) + '. See README.md; X_train_clean.csv alone is insufficient.')
    train, test, labels = [pd.read_csv(p) for p in paths]
    for name, frame in [('X_train', train), ('X_test', test), ('y_train', labels)]:
        if ID not in frame or frame[ID].isna().any() or not frame[ID].is_unique:
            raise ValueError(f'{name} must have unique nonmissing {ID} identifiers')
    if 'MathScore' not in labels or labels.MathScore.isna().any():
        raise ValueError('y_train needs a nonmissing MathScore target')
    if set(train[ID]) != set(labels[ID]):
        raise ValueError('Training feature IDs and label IDs must match exactly')
    if 'Year' not in train or 'Year' not in test:
        raise ValueError('Both feature files need Year')
    if not set(train.Year.unique()) <= {2015, 2018, 2022} or not set(test.Year.unique()) <= {2015, 2018, 2022}:
        raise ValueError('Unsupported or missing Year; expected 2015, 2018, 2022')
    if set(train.columns) != set(test.columns):
        raise ValueError('Training/test feature column sets must match')
    if 'MathScore' in train or 'MathScore' in test:
        raise ValueError('Target must not appear in feature files')
    labels = train[[ID]].merge(labels[[ID, 'MathScore']], on=ID, validate='one_to_one')
    if debug_rows is not None:
        if not isinstance(debug_rows, int) or debug_rows < 1:
            raise ValueError('debug_rows must be a positive integer or None')
        train, test = train.head(debug_rows), test.head(debug_rows)
        labels = labels[labels[ID].isin(train[ID])]
    return train, test, labels
