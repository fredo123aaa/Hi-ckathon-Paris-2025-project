import pandas as pd
import pytest
from data_setup import load_competition_data


def make_files(path):
    pd.DataFrame({'Unnamed: 0': [1, 2, 3], 'Year': [2015, 2018, 2022], 'feature': [4, 5, 6]}).to_csv(path / 'X_train.csv', index=False)
    pd.DataFrame({'Unnamed: 0': [4, 5, 6], 'Year': [2015, 2018, 2022], 'feature': [4, 5, 6]}).to_csv(path / 'X_test.csv', index=False)
    pd.DataFrame({'Unnamed: 0': [3, 1, 2], 'MathScore': [30, 10, 20]}).to_csv(path / 'y_train.csv', index=False)


def test_missing_inputs_are_explicit(tmp_path):
    with pytest.raises(FileNotFoundError, match='y_train.csv'):
        load_competition_data(tmp_path)


def test_full_data_default_and_debug_labels_align_by_id(tmp_path):
    make_files(tmp_path)
    train, test, labels = load_competition_data(tmp_path)
    assert len(train) == 3 and len(test) == 3
    assert labels.MathScore.tolist() == [10, 20, 30]
    train, test, labels = load_competition_data(tmp_path, debug_rows=2)
    assert labels.MathScore.tolist() == [10, 20]


def test_duplicate_labels_fail(tmp_path):
    make_files(tmp_path)
    pd.DataFrame({'Unnamed: 0': [1, 1, 2], 'MathScore': [10, 20, 30]}).to_csv(tmp_path / 'y_train.csv', index=False)
    with pytest.raises(ValueError, match='unique'):
        load_competition_data(tmp_path)


def test_notebook_trains_and_exports_all_years_with_missing_categories(tmp_path, monkeypatch):
    import json
    import numpy as np
    from pathlib import Path
    from catboost import CatBoostRegressor
    notebook = json.loads((Path(__file__).parents[1] / 'notebook.ipynb').read_text())
    rng = np.random.default_rng(0)
    train = pd.DataFrame({'Unnamed: 0': np.arange(120), 'Year': np.repeat([2015, 2018, 2022], 40),
                          'numeric': rng.normal(size=120), 'category': ['a', None, 'b', 'a'] * 30,
                          'empty_feature': np.nan})
    labels = pd.DataFrame({'Unnamed: 0': train['Unnamed: 0'], 'MathScore': 400 + 20 * train.numeric})
    test = train.groupby('Year', group_keys=False).head(2).copy()
    test['Unnamed: 0'] += 1000
    namespace = {'df_train': train, 'df_test': test, 'y_train': labels, 'DEBUG_ROWS': None}
    exec(''.join(notebook['cells'][5]['source']), namespace)
    exec(''.join(notebook['cells'][7]['source']), namespace)

    # Exercise the actual notebook flow with a small training budget and real CatBoost.
    def small_model(**kwargs):
        kwargs.update(iterations=8, verbose=False, allow_writing_files=False, thread_count=1)
        return CatBoostRegressor(**kwargs)
    namespace['CatBoostRegressor'] = small_model
    monkeypatch.chdir(tmp_path)
    exec(''.join(notebook['cells'][8]['source']), namespace)
    exec(''.join(notebook['cells'][9]['source']), namespace)
    submission = pd.read_csv(tmp_path / 'submission_catboost.csv')
    assert submission.ID.tolist() == test['Unnamed: 0'].tolist()
    assert len(submission) == 6 and submission.MathScore.notna().all()
    assert all('Unnamed: 0' not in features for features in namespace['top_feats'].values())
    assert all('empty_feature' not in features for features in namespace['top_feats'].values())
