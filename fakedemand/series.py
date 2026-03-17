import datetime
import pandas as pd

import seaborn as sns
import matplotlib.pyplot as plt

class Row:
    date_left = datetime.date(2022, 1, 1)
    date_right = datetime.date(2023, 1, 1)
    date_freq = 'D'

    @property
    def date_range(self):
        return pd.date_range(self.date_left,
                             self.date_right,
                             freq=self.date_freq)

    @property
    def num_points(self):
        return self.date_range.shape[0]

    def __init__(self, idx, factors, date_left=None, date_right=None, date_freq=None, **kwargs):
        # Allow overriding date period per row instance before activating factors
        if date_left is not None:
            self.date_left = date_left
        if date_right is not None:
            self.date_right = date_right
        if date_freq is not None:
            self.date_freq = date_freq

        self.factors = self.activate_factors(factors)
        self.idx = idx  # autoincrease?

    def __repr__(self):
        return f'{self.idx}:row:'

    def activate_factors(self, factors):
        for n, factor in enumerate(factors):
            factor.previous_plug_in_dependencies = factors[:n]  # here it is
            factor.date_left = self.date_left
            factor.date_right = self.date_right
            factor.date_freq = self.date_freq

            factor.apply()

        return factors

    def get_pandas_df(self):
        '''Add melting'''

        d = {}
        for factor in self.factors:
            d[factor.name] = factor.processed_values

        d['date'] = self.date_range
        d['id'] = self.idx

        self.df = pd.DataFrame(d)
        return self.df

    def render_pandas_df(self, column='sales', title=None, show_promo_points=True):
        self.get_pandas_df()
        if column in self.df.columns:
            plt.figure(figsize=(20, 3))
            if title is not None:
                plt.title(f'{title}:{column}')
            else:
                plt.title(f'{self.__str__()}:{column}')
            sns.lineplot(data=self.df, x='date', y=column)
            
            # Add promo points using the promo factor's feature_view flags
            if show_promo_points:
                for factor in self.factors:
                    if factor.name == 'promo' and hasattr(factor, 'feature_view'):
                        try:
                            promo_flags = factor.feature_view()
                            if promo_flags is not None and len(promo_flags) == len(self.df):
                                # Find where promo flags are 1 (active promotions)
                                promo_indices = [i for i, flag in enumerate(promo_flags) if flag == 1]
                                if promo_indices:
                                    promo_data = self.df.iloc[promo_indices]
                                    plt.scatter(promo_data['date'], promo_data[column], 
                                               color='red', s=50, zorder=5, 
                                               label='Promo', alpha=0.7, marker='o')
                                break
                        except Exception:
                            pass

        plt.show(block=True)
        plt.interactive(False)


