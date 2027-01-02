import pandas as pd
import numpy as np
import glob
import argparse
from pathlib import Path
from datetime import datetime


def ensure_datetime(df, date_col='Date'):
    
    df = df.copy()

    if date_col not in df.columns:
        raise ValueError(f"Missing column: {date_col}")

    if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
        df[date_col] = pd.to_datetime(
            df[date_col],
            dayfirst=True,
            errors='raise'
        )

    if df[date_col].isna().any():
        raise ValueError(f"{date_col} contains missing dates.")

    return df



def get_subjective_result_col(team_df, home_col_name = 'HomeTeam', away_col_name = 'AwayTeam', outcome_col_name = 'FTR'):
    """
    Returns a DataFrame with an additional column 'subjective_result' indicating the subjective outcome (Win, Draw, Loss)
    for the team of interest in each game.

    Parameters
    ----------
    team_df : DataFrame
        The DataFrame containing the team's games.
    home_col_name : str
        The name of the column in `team_df` that contains the home team names.
    away_col_name : str
        The name of the column in `team_df` that contains the away team names.
    outcome_col_name : str
        The name of the column in `team_df` that contains the game outcomes.

    Returns
    -------
    DataFrame
        A copy of `team_df` with an additional column 'subjective_result' indicating
        the subjective outcome of the game for the team of interest.
    """

    results = []

    team_name_str = team_df[home_col_name].mode().values[0]

    for h, a, ftr in zip(team_df[home_col_name], team_df[away_col_name], team_df[outcome_col_name]):
        if (h == team_name_str) & (ftr == 'H'):
            results.append('W')
        elif (a == team_name_str) & (ftr == 'A'):
            results.append('W')
        elif (h == team_name_str) & (ftr == 'D'):
            results.append('Draw')
        elif (a == team_name_str) & (ftr == 'D'):
            results.append('Draw')
        elif (h == team_name_str) & (ftr == 'A'):
            results.append('L')
        elif (a == team_name_str) & (ftr == 'H'):
            results.append('L')
        else :
            print(team_name_str, h, a, ftr)

    new_frame = team_df.copy()

    try :
        new_frame['subjective_result'] = results
    except ValueError as e :
        print( 'The shape of new_frame is {}'.format(new_frame.shape), '\n' )
        print( 'new_frame frame looks like this :', '\n' )
        print( new_frame.head(), '\n' )
        print( 'results looks like this :' , '\n' )
        print( results[ : 15], '\n' )
        print(e)

    return new_frame

def num_outcomes_last_n_games(df, outcome = 'W', n=5):
    """
    Returns a DataFrame with an additional column indicating the number of a specific outcome in the last n     games.

    Parameters
    ----------
    df : DataFrame
        The DataFrame containing the team's games with subjective results.
    outcome : str
        The specific outcome to count ('W', 'Draw', 'L').
    n : int, optional
        The number of past games to consider for counting the specific outcome.

    Returns
    -------
    DataFrame
        A copy of `df` with an additional column named 'num_<outcome>_last_<n>' indicating the number of times the specific outcome occurred in the last n games.
    """
    if ( outcome not in ['W', 'Draw', 'L'] ) and ( isinstance(outcome, str) ) :
        raise ValueError("The outcome must be one of 'W', 'Draw', or 'L'.")


    new_df = df.copy()
    team_name = new_df['HomeTeam'].mode().values[0]
    new_df["TeamName"] = team_name
    outcomes = new_df['subjective_result'].tolist()

    for o in outcome :
        num_outcomes_last_n = [ outcomes[ max(i - n,  0) : i ].count(o) for i, _ in enumerate(outcomes) ]

        new_df[f'num_{o}_last_{n}'] = num_outcomes_last_n
        new_df[f'whose_num_{o}_last_{n}'] = [ team_name for _ in range( new_df.shape[0] ) ]
        nans_before = new_df.isna().sum().sum()
        new_df.iloc[ : n, new_df.columns.get_loc(f'num_{o}_last_{n}') ] = np.nan
        nans_after = new_df.isna().sum().sum()

        assert new_df.isnull().sum().sum() == 5 or len(new_df) <= 38, "There should be 5 NaNs, as we don't have 5 previous games for first 5 games of the season"


    return new_df


def num_outcomes_last_n_games_wholesale(frame, home_col_name = 'HomeTeam',\
                                        away_col_name = 'AwayTeam', outcome_col_name = 'FTR',\
                                        outcome = 'W', n=5, ordering_col = 'Date'):
    """
    Applies the num_outcomes_last_n_games function to each team in the dataset and returns a DataFrame with the results.

    Parameters
    ----------
    frame : DataFrame
        The original DataFrame containing all games.
    home_col_name : str
        The name of the column in `frame` that contains the home team names.
    away_col_name : str
        The name of the column in `frame` that contains the away team names.
    outcome_col_name : str
        The name of the column in `frame` that contains the game outcomes from the perspective of the home team (H for home win, A           for away win, D for draw).
    outcome : str
        The specific outcome to count ('W', 'Draw', 'L').
    n : int, optional
        The number of past games to consider for counting the specific outcome.

    Returns
    -------
    DataFrame
        A DataFrame with an additional column for each team indicating the number of times the specific outcome occurred in the last         n games.
    """

    dataframe = frame.copy()
    dataframe = ensure_datetime(dataframe, date_col = ordering_col)
    dataframe = dataframe.sort_values(by = ordering_col)

    teams = []
    seen = set()

    for t in dataframe[home_col_name] :
        if t in seen :
            continue
        else :
            teams.append(t)
            seen.add(t)

    teams_frames = [dataframe[(dataframe[home_col_name] == t) | (dataframe[away_col_name] == t)] for t in teams]
    teams_subj_outcomes_frames = [ get_subjective_result_col(\
                                                             team_df=t, home_col_name=home_col_name,\
                                                             away_col_name=away_col_name, outcome_col_name=outcome_col_name)\
                                  for t in teams_frames ]

    teams_data_ready = [ num_outcomes_last_n_games(\
                                                   df=t,\
                                                   outcome=outcome,\
                                                   n=n)\
                        for t in teams_subj_outcomes_frames ]

    whole_data = pd.concat(teams_data_ready, ignore_index=True)

    keys = [home_col_name, away_col_name, ordering_col]

    result = dataframe.copy()

    outcomes = [outcome] if isinstance(outcome, str) else outcome

    for o in outcomes:

        feature_col = f'num_{o}_last_{n}'
        whose_col = f'whose_num_{o}_last_{n}'

        home_features = whole_data.loc[
            whole_data[whose_col] == whole_data[home_col_name],
            keys + [feature_col]
        ].rename(columns={
            feature_col: f'home_{feature_col}'
        })

        away_features = whole_data.loc[
            whole_data[whose_col] == whole_data[away_col_name],
            keys + [feature_col]
        ].rename(columns={
            feature_col: f'away_{feature_col}'
        })

        result = result.merge(
            home_features,
            on=keys,
            how='left',
            validate='one_to_one'
        )

        result = result.merge(
            away_features,
            on=keys,
            how='left',
            validate='one_to_one'
        )

    return result.reset_index(drop=True)

def get_scored_sth_conceded_sth_columns(team_df, col_names : list, home_col_name = 'HomeTeam', away_col_name = 'AwayTeam') :

    """
    Calculate the scored and conceded values for a specific team from a DataFrame.

    Parameters
    ----------
    team_df : pandas.DataFrame
        DataFrame containing match data with columns for home and away teams and their respective statistics.
        Here the data is only for 1 specific team and all their opponents throughout the season.
    col_names : list of str
        List of column names to be processed. Columns should be either home or away statistics, like Full Time Home Goals.
    home_col_name : str, optional
        Name of the column representing the home team (default is 'HomeTeam').
    away_col_name : str, optional
        Name of the column representing the away team (default is 'AwayTeam').

    Returns
    -------
    pandas.DataFrame
        DataFrame with additional columns for scored and conceded values for the team.

    Raises
    ------
    ValueError
        If any column name in col_names contains both 'H' and 'A'.

    Notes
    -----
    The function assumes that the team name is the mode (most frequent value) of the 'HomeTeam' column.
    It adds new columns to the DataFrame for each input column, indicating the scored and conceded values
    for the specified team when playing at home or away. It also adds columns 'scored_by_team' and
    'conceded_by_team' which are the sum of scored and conceded values respectively.

    Output cols description
    ***********************

    FTHG_scored - 'we' scored as the home team
    FTHG_conceded 'we' are the home team and these are our opponents goals
    FTAG_conceded  'we' conceded as the away team
    FTAG_scored 'we' scored as the away team
    home_FTHG_FTAG_scored_by_team_last_5 - goals scored anywhere in last 5 games by the team which 'now' is the home team
    home_FTHG_FTAG_conceded_by_team_last_5 - goals conceded anywhere in last 5 games by the team which 'now' is the home team
    away_FTHG_FTAG_scored_by_team_last_5 - goals scored anywhere in last 5 games by the team which 'now' is the away team
    away_FTHG_FTAG_conceded_by_team_last_5 - goals conceded anywhere in last 5 games by the team which 'now' is the away team

    Example
    -------
    selected_cols = ['HomeTeam', 'AwayTeam', 'FTHG', 'FTAG']
    arsenal_subset = trainset[ ( trainset['HomeTeam'] == 'Arsenal' ) | ( trainset['AwayTeam'] == 'Arsenal' ) ] [ selected_cols ]
    print( arsenal_subset.head() )

              HomeTeam  AwayTeam  FTHG  FTAG
        7     Arsenal  Man City     0     2
        11    Chelsea   Arsenal     3     2
        20    Arsenal  West Ham     3     1
        38    Cardiff   Arsenal     2     3
        44  Newcastle   Arsenal     1     2

    processed_arsenal_subset = get_scored_sth_conceded_sth_columns( arsenal_subset, [ "FTHG", "FTAG" ] )
    print( processed_arsenal_subset.head() )

    """
    team_df = team_df.copy()

    if any(c for c in col_names if ("H" in c) and ("A" in c)) :
        raise ValueError("Columns containing both 'H' and 'A' are currently not supported !")

    team_name = team_df.HomeTeam.mode().iloc[0]
    team_df['TeamName'] = [ team_name for _ in range( len ( team_df ) ) ]

    home_columns = [c for c in col_names if "H" in c]
    away_columns = [c for c in col_names if "A" in c]

    for h, a in zip( home_columns, away_columns ) :

        scored_h = []
        conceded_h = []
        scored_a = []
        conceded_a = []


        for home_team, away_team, home_column_value, away_column_value in zip( team_df [ home_col_name ],\
                                                                              team_df [ away_col_name ],\
                                                                              team_df [ h ],  team_df [ a ] ) :

            if home_team == team_name :
                scored_h.append(home_column_value)
                conceded_h.append(away_column_value)
                scored_a.append(np.nan)
                conceded_a.append(np.nan)


            elif away_team == team_name :
                scored_a.append(away_column_value)
                conceded_a.append(home_column_value)
                scored_h.append(np.nan)
                conceded_h.append(np.nan)



        team_df[h + '_scored'] = scored_h
        team_df[h + '_conceded'] = conceded_h
        team_df[a + '_scored'] = scored_a
        team_df[a + '_conceded'] = conceded_a
        ha = h + '_' + a + '_'
        team_df[ha + 'scored_by_team'] = team_df[[h + '_scored', a + '_scored']].sum(axis = 1)
        team_df[ha + 'conceded_by_team'] = team_df[[h + '_conceded', a + '_conceded']].sum(axis = 1)





    return team_df


def get_scored_sth_conceded_sth_columns_for_every_team(df, col_names, n = 5, home_col_name = 'HomeTeam',\
                                                       away_col_name = 'AwayTeam', col_order_by = None):
    """
    Calculate scored and conceded columns for every team in the dataset
    and add rolling sums for the last n games for those columns.

    Parameters
    ----------
    df : pandas.DataFrame
        The input dataframe containing match data.
    col_names : list of str
        List of column names to be processed. Should contain at least one home team column and one away team column.
    n : int, optional
        The number of games to consider for the rolling sum, by default 5.
    home_col_name : str, optional
        The column name representing the home team, by default 'HomeTeam'.
    away_col_name : str, optional
        The column name representing the away team, by default 'AwayTeam'.
    col_order_by : str, optional
        The column name representing the column which allow to sort the data chronologically, by default 'DateNum'.

    Returns
    -------
    pandas.DataFrame
        The dataframe with additional columns for scored and conceded goals, including rolling sums for the last n games.

    Raises
    ------
    ValueError
        If any column name contains both 'H' and 'A'.
        If less than two column names are provided in col_names.

    Notes
    -----
    The function assumes that the input dataframe has a suitable column for sorting purposes. By default, column 'DateNum' is used.
    The function will raise an assertion error if the output dataframe does not have twice the number of rows as the input dataframe.
    """
    df = ensure_datetime(df, date_col='Date')

    if col_order_by is None :
      col_order_by = ['Date', 'HomeTeam', 'AwayTeam']

    start_length = df.shape[0]

    if any(c for c in col_names if ("H" in c) and ("A" in c)):
        raise ValueError("Columns containing both 'H' and 'A' are currently not supported!")

    if len(col_names) < 2:
        err_msg = "There should be at least 1 column name of the home team and the corresponding column name of the away team!"
        raise ValueError(err_msg)

    outset_cols = df.columns.tolist()

    teams = set(df.HomeTeam.unique().tolist() + df.AwayTeam.unique().tolist())
    df = df.copy()

    home_columns = [c for c in col_names if "H" in c]
    away_columns = [c for c in col_names if "A" in c]
    home_away_col_names = [h + '_' + a + '_' for h, a in zip(home_columns, away_columns)]

    subjective_cols_scored = [h + 'scored_by_team' for h in home_away_col_names]
    subjective_cols_conceded = [h + 'conceded_by_team' for h in home_away_col_names]

    team_frames = []

    for team in teams :

        team_frame = df[(df.HomeTeam == team) | (df.AwayTeam == team)]
        team_frame = get_scored_sth_conceded_sth_columns(team_df = team_frame, col_names = col_names,\
                                                         home_col_name = home_col_name, away_col_name = away_col_name)

        for s in subjective_cols_scored:
            team_frame[s + f"_last_{n}"] = team_frame[s].rolling(n, closed = "left").sum()

        for c in subjective_cols_conceded:
           team_frame[c + f"_last_{n}"] = team_frame[c].rolling(n, closed = "left").sum()

        team_frames.append(team_frame)

    big_frame = pd.concat(team_frames, axis = 0)
    big_frame = big_frame.sort_values(by = col_order_by)

    end_length = big_frame.shape[0]
    msg = "We 've got the unexpected number of records! The initial number of records was {} and at the output {} instead of expected {}"
    msg = msg.format(start_length, end_length, 2 * start_length)

    assert end_length == 2 * start_length, msg

    return big_frame

def convert_frame_with_two_rows_per_game_to_frame_with_one_row_per_game(frame, drop_helper_cols = True, columns_to_assign_to_sides = None):
    """
    Convert a DataFrame with two rows per game (one for each team) to a DataFrame with one row per game.

    Parameters
    ----------
    frame : pandas.DataFrame
        The input DataFrame containing game data with two rows per game. The DataFrame should include columns
        such as 'TeamName', 'HomeTeam', 'AwayTeam', 'FTHG_scored', 'FTHG_conceded', 'FTAG_scored', 'FTAG_conceded',
        'FTHG_FTAG_scored_by_team', 'FTHG_FTAG_conceded_by_team', 'FTHG_FTAG_scored_by_team_last_5', and
        'FTHG_FTAG_conceded_by_team_last_5'.

    Returns
    -------
    pandas.DataFrame
        A DataFrame with one row per game, where columns related to scoring and conceding are prefixed with 'home_'
        or 'away_' to indicate the respective team.

    Notes
    -----
    The function assumes that the input DataFrame has columns 'HomeTeam', 'AwayTeam', and 'TeamName' to identify
    the teams involved in each game. It also assumes that columns related to scoring and conceding have specific
    substrings ('scored_by_team_last' and 'conceded_by_team_last') in their names.

    Example
    -------
    >>> frame_with_one_row_per_game = convert_frame_with_two_rows_per_game_to_frame_with_one_row_per_game(frame_with_scored_conced)
    """
    if columns_to_assign_to_sides is None :
        columns_to_assign_to_sides = ['scored_by_team_last', 'conceded_by_team_last', 'num_W_last_5']

    frame = frame.copy()

    for idx, row in frame.iterrows():

        for col_name in row.index:

            if ( any(c in col_name for c in columns_to_assign_to_sides) ) and ( not any( col_name.startswith(s) for s in ['whose', 'home', 'away'] ) ) :

                if row["TeamName"] == row["HomeTeam"]:
                    frame.loc[idx, "home_" + col_name] = row[col_name]

                elif row["TeamName"] == row["AwayTeam"]:
                    frame.loc[idx, "away_" + col_name] = row[col_name]

    obsolete_cols = ['TeamName', 'FTHG_scored', 'FTHG_conceded', 'FTAG_scored', 'FTAG_conceded', 'FTHG_FTAG_scored_by_team',
                     'FTHG_FTAG_conceded_by_team', 'FTHG_FTAG_scored_by_team_last_5', 'FTHG_FTAG_conceded_by_team_last_5',
                    'HST_AST_scored_by_team_last_5', 'HST_AST_conceded_by_team_last_5']

    basic_cols = ['Date', 'DateNum', 'HomeTeam', 'AwayTeam', 'FTR', 'Div', 'FTHG', 'FTAG', 'HTHG', 'HTAG', 'HTR',\
                  'Referee', 'HS', 'AS', 'HST', 'AST', 'HF', 'AF', 'HC', 'AC', 'HY', 'AY', 'HR', 'AR']

    obsolete_cols = [ c for c in frame.columns\
                     if not (  ( c.startswith('home') ) or ( c.startswith('away') ) or ( c in  basic_cols ) ) ]

    if drop_helper_cols :
        frame = frame.drop(obsolete_cols, axis = 1)

    frame = frame.drop_duplicates()

    return frame

def get_running_totals_of_features(df, col_names, n = 5, home_col_name = 'HomeTeam', away_col_name = 'AwayTeam',\
                                   every_col = False, features_only = False, col_order_by = "Date", drop_helper_cols = True) :
    """
    Calculate running totals of specified features for home and away teams over a given number of past games.

    Parameters
    ----------
    df : pandas.DataFrame
        The input dataframe containing match data.
    col_names : list of str
        List of column names for which running totals are to be calculated.
        Should include both home and away team columns.
    n : int, optional
        The number of past games to consider for running totals (default is 5).
    home_col_name : str, optional
        The column name representing the home team (default is 'HomeTeam').
    away_col_name : str, optional
        The column name representing the away team (default is 'AwayTeam').
    every_col : bool, optional
        If True, return the dataframe with all columns including intermediate calculations (default is False).
    features_only : bool, optional
        If True, return only the columns with running totals plus essential columns identifying each game (default is False).
    col_order_by : str, optional
        The column name to order the dataframe by before calculating running totals (default is 'Date').

    Returns
    -------
    pandas.DataFrame
        A dataframe with running totals of specified features. The columns returned depend on the values of
        `every_col` and `features_only` parameters.

    Raises
    ------
    ValueError
        If any column name contains both 'H' and 'A'.
        If less than 2 column names are provided.
    """

    if any(c for c in col_names if ("H" in c) and ("A" in c)) :
        raise ValueError("Columns containing both 'H' and 'A' are currently not supported !")

    if len(col_names) < 2 :
        err_msg = "There should be at least 1 column name of the home team and the corresponding column name of the away team!"
        raise ValueError(err_msg)

    outset_cols = df.columns.tolist()

    teams = set( df.HomeTeam.unique().tolist() + df.AwayTeam.unique().tolist() )
    df = df.copy()
    df = ensure_datetime(df, date_col = col_order_by)
    df = df.sort_values(by = col_order_by)

    home_columns = [c for c in col_names if "H" in c]
    away_columns = [c for c in col_names if "A" in c]
    home_away_col_names = [ h + '_' + a + '_' for h, a in zip(home_columns, away_columns) ]

    subjective_cols_scored = [h + 'scored_by_team' for h in home_away_col_names]
    subjective_cols_conceded = [h + 'conceded_by_team' for h in home_away_col_names]

    big_frame = get_scored_sth_conceded_sth_columns_for_every_team(df = df, col_names = col_names, n = n,\
                                                                   home_col_name = home_col_name, away_col_name = away_col_name,\
                                                                   col_order_by = col_order_by)


    big_frame = convert_frame_with_two_rows_per_game_to_frame_with_one_row_per_game( frame = big_frame, drop_helper_cols = drop_helper_cols )


    big_frame = big_frame.sort_values(by = ['Date', 'HomeTeam', 'AwayTeam'])


    if every_col :
        return big_frame

    predictive_cols = [c for c in big_frame.columns if c.endswith("_last_{}".format( n ) ) ]

    if features_only :
        return big_frame [ ["Date", "DateNum", "HomeTeam", "AwayTeam"] + predictive_cols + ["FTR"] ]


    if drop_helper_cols :

      cols_available = [ o for o in outset_cols if o in big_frame.columns ]

      return big_frame [ cols_available + predictive_cols ]

    return big_frame [ outset_cols + predictive_cols ]

def perform_feature_engineering(dataset_train, dataset_test, col_names = None, n = 5, home_col_name = 'HomeTeam', away_col_name = 'AwayTeam',\
                                   every_col = False, features_only = False, col_order_by = "Date", outcome_col_name = 'FTR',\
                                        outcome = 'W', ordering_col = 'Date', only_outcomes = False, drop_helper_cols = True) :
    """
    Perform feature engineering on training and test datasets.

    Parameters
    ----------
    dataset_train : pd.DataFrame
        The training dataset.
    dataset_test : pd.DataFrame
        The test dataset.
    col_names : list of str
        List of column names to be used for calculating running totals.
    n : int, optional
        Number of previous games to consider for calculating number of wins/draws/losses (default is 5).
    home_col_name : str, optional
        Column name representing the home team (default is 'HomeTeam').
    away_col_name : str, optional
        Column name representing the away team (default is 'AwayTeam').
    every_col : bool, optional
        Whether to return df with every column, including those used for intermediate calculations (default is False).
    features_only : bool, optional
        Whether to return only the engineered features (default is False).
    col_order_by : str, optional
        Column name to order the dataset by (default is 'Date').
    outcome_col_name : str, optional
        Column name representing the outcome of the game (default is 'FTR').
    outcome : str, optional
        Specific outcome to consider (default is 'W').
    ordering_col : str, optional
        Column name to order the dataset by (default is 'Date').

    Returns
    -------
    dataset_train_with_running_tot : pd.DataFrame
        The training dataset with engineered features.
    dataset_test_with_running_tot : pd.DataFrame
        The test dataset with engineered features.
    """

    if isinstance(outcome, list) :
        outcome = outcome
    else :
        outcome = [ outcome ]

    if col_names is None :
        col_names = ['FTHG', 'FTAG', 'HS', 'AS', 'HST', 'AST', 'HC', 'AC', 'HF', 'AF', 'HY', 'AY']

    print("In perform_feture_engineering the shape of input training dataset is {}".format(dataset_train.shape))

    dataset_train = dataset_train.copy()
    dataset_test = dataset_test.copy()

    dataset_train = ensure_datetime(dataset_train, date_col = ordering_col)
    dataset_test = ensure_datetime(dataset_test, date_col = ordering_col)

    keys = ['Date', 'HomeTeam', 'AwayTeam']
    # 1. Preserve match
    train_keys = dataset_train[keys].copy()
    test_keys = dataset_test[keys].copy()

    # 2. Combine datasets
    combined = pd.concat(
        [dataset_train, dataset_test],
        ignore_index=True
    )

    # 3. Sort chronologically
    combined = combined.sort_values(keys)


    combined_with_outcomes = num_outcomes_last_n_games_wholesale(frame = combined, home_col_name = home_col_name, away_col_name = away_col_name, outcome_col_name = outcome_col_name,\
                                          outcome = outcome, n = n, ordering_col = ordering_col)

    combined_with_outcomes['Game'] = combined_with_outcomes['Date'].dt.strftime('%Y-%m-%d') +\
        ' - ' + combined_with_outcomes['HomeTeam'] + ' : ' + combined_with_outcomes['AwayTeam']
    combined_with_outcomes.set_index('Game', inplace=True)

    combined_with_outcomes.dropna(inplace = True)


    if only_outcomes :

        subset = ["Date", "HomeTeam", "AwayTeam", "FTR"]
        
        train = combined_with_outcomes.merge(train_keys, on=keys, validate='one_to_one')
        test = combined_with_outcomes.merge(test_keys, on=keys, validate='one_to_one')

        print("In perform_feture_engineering the shape of output training dataset is {}".format(train.shape))

        return train.dropna().drop_duplicates(subset = subset), test.dropna().drop_duplicates(subset = subset)

   

    # assert dataset_train_with_outcomes.shape[0] == 197, "We got unexpected number ({}) of records in the training dataset !"\
    #     .format(dataset_train_with_outcomes.shape[0])


    dataset_with_running_tot = get_running_totals_of_features(df = combined, col_names = col_names, n = n, home_col_name = home_col_name, away_col_name = away_col_name,\
                                     every_col = every_col, features_only = features_only, col_order_by = ordering_col )
    
    old_shape = dataset_with_running_tot.shape
    dataset_with_running_tot = dataset_with_running_tot.drop_duplicates(subset = ['Date', 'HomeTeam', 'AwayTeam'])
    dataset_with_running_tot['Game'] = dataset_with_running_tot['Date'].dt.strftime('%Y-%m-%d') + ' - ' + dataset_with_running_tot['HomeTeam']\
        + ' : ' + dataset_with_running_tot['AwayTeam']
    dataset_with_running_tot.set_index('Game', inplace=True)

    dataset_with_running_tot.dropna(inplace = True)
    
    print("The shape of old dataset was {} and the shape of the new one is {}".format( old_shape, dataset_with_running_tot.shape ) )


    
    
    # print(dataset_with_running_tot.columns, dataset_with_running_tot.index)
    # print()
    # print(combined_with_outcomes.columns, combined_with_outcomes.index)

    

    dataset_with_run_tot_plus_outcomes = pd.merge(dataset_with_running_tot.reset_index(), combined_with_outcomes.reset_index(),\
                                                  on=keys, validate='one_to_one')

    predictive_cols = [c for c in dataset_with_run_tot_plus_outcomes.columns if\
                       ( c.endswith("_last_{}".format( n ) ) ) and ( ( 'home' in c ) or ( 'away' in c ) ) ]

    dataset_with_run_tot_plus_outcomes = dataset_with_run_tot_plus_outcomes\
        .loc[:, ~dataset_with_run_tot_plus_outcomes.columns.str.endswith('_y')]
    dataset_with_run_tot_plus_outcomes.columns = dataset_with_run_tot_plus_outcomes.columns.str.replace(r'_x$', '', regex=True)

    train = dataset_with_run_tot_plus_outcomes.merge(train_keys, on=keys, validate='one_to_one')
    test = dataset_with_run_tot_plus_outcomes.merge(test_keys, on=keys, validate='one_to_one')

    train.set_index('Game', inplace=True)
    test.set_index('Game', inplace=True)

    y_train = train[outcome_col_name].copy()
    y_test = test[outcome_col_name].copy()
    train.drop(columns = [outcome_col_name], inplace = True)
    test.drop(columns = [outcome_col_name], inplace = True)

    if features_only :
      return train[ predictive_cols ], y_train, test[ predictive_cols ], y_test
      #d.drop(columns = ['Date', 'DateNum', 'HomeTeam', 'AwayTeam'], axis = 1, inplace = True)



    #if features_only :
     #   return big_frame [ ["Date", "DateNum", "HomeTeam", "AwayTeam"] + predictive_cols + ["FTR"] ]

    print("In perform_feture_engineering the shape of output training dataset is {}".format(dataset_with_run_tot_plus_outcomes.shape))

    return train[ predictive_cols ], y_train, test[ predictive_cols ], y_test

# train_paths = glob.glob("./trainset_*.csv")
# test_paths = glob.glob("./testset_*.csv")
# trainset = pd.read_csv(train_paths[0])
# testset = pd.read_csv(test_paths[0])

# print('\n', trainset.head(), '\n')
# print('\n', testset.head(), '\n')

# X_train_run_tot, X_test_run_tot    = perform_feature_engineering(trainset, testset, outcome = ["W", "Draw", "L"], col_names = ['FTHG', 'FTAG', 'HS', 'AS', 'HST', 'AST', 'HC', 'AC', 'HF', 'AF', 'HY', 'AY' ] ,\
#                                                                                features_only=True, only_outcomes = True)

# X_train_run_tot, y_train, X_test_run_tot, y_test = perform_feature_engineering(trainset, testset, outcome = ["W", "Draw", "L"], col_names = ['FTHG', 'FTAG', 'HS', 'AS', 'HST', 'AST', 'HC', 'AC', 'HF', 'AF', 'HY', 'AY' ] ,\
#                                                                                features_only=True, only_outcomes = False)
# X_train_run_tot.sample(n=10).to_csv('X_train_run_tot.csv', index=True)
# X_train_run_tot.HomeTeam.isin(['Brighton', 'Burnley', 'Cardiff', 'Crystal Palace', 'Fulham'])
# city = trainset[( trainset.HomeTeam == "Man City" ) | ( trainset.AwayTeam == "Man City" )]
# print('\n', city, '\n')

def main():
    parser = argparse.ArgumentParser(
        description="Football feature engineering pipeline"
    )

    parser.add_argument(
        "train_file",
        nargs="?",
        default="data/trainset_2026-12-28 00-41-07.csv"
    )

    parser.add_argument(
        "test_file",
        nargs="?",
        default="data/testset_2026-12-28 00-41-07.csv"
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed")
    )

    args = parser.parse_args()

    cols = [
    'Div', 'Date', 'HomeTeam', 'AwayTeam',
    'FTHG', 'FTAG', 'HTHG', 'HTAG', 'HTR',
    'Referee', 'HS', 'AS', 'HST', 'AST',
    'HF', 'AF', 'HC', 'AC', 'HY', 'AY',
    'HR', 'AR', 'FTR'
]

    train_df = pd.read_csv(args.train_file)[cols]
    test_df = pd.read_csv(args.test_file)[cols]

    X_train, y_train, X_test, y_test = perform_feature_engineering(train_df, test_df)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    X_train.to_csv(args.output_dir / f"X_train_{timestamp}.csv")
    y_train.to_csv(args.output_dir / f"y_train_{timestamp}.csv")
    X_test.to_csv(args.output_dir / f"X_test_{timestamp}.csv")
    y_test.to_csv(args.output_dir / f"y_test_{timestamp}.csv")

    print(f"Input shapes: train-{train_df.shape}, test-{test_df.shape}")
    print(f"Output shapes: train-{X_train.shape}, test-{X_test.shape}")


if __name__ == "__main__":
    main()