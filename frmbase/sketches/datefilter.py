# -*- coding: utf-8 -*-
"""
An illustration of composable filters at work.

I'm generally not a fan of composable filters than
exist seperate from the data, but I thought this approach
was clever enough to save incase I want to try it again
in the future.

Every filter implements a get_index() function that returns
a boolean array of dataframe rows that match the test condition.
The also implement an `apply` method which returns a filtered
dataframe. This second method is implemented in the base class.

Every filter then just has to implement the get_index method.
See, for example, `DayOfYear` or `MonthFilter`

What makes this interesting is the implement of __and__ and __or__.
By creating two "composable" classes that combine filters
with either "and" or "or" operations we can do things like


#Get the days around the start of the month::
    f1 = DayFilter(after=25)
    f2 = DayFilter(after=4)
    f3 = f1 & f2

    df = f3.apply(df)

It would be easy to implement a not filter as well as a xor or a nand,
if such complicated filtering was required.
"""

from ipdb import set_trace as idebug
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

import frmplots.plots as fplots


class AbstractDateFilter:
    """Filter a dataframe by date

    Date filters can be combined

    ```
    f1 = DayOfYearFilter(30, 60) #Only days 30 through 60
    f2 = YearFilter(2025)  #Years 2025 and beyond

    #f3 selects only days 30 through 60 in years 2025 and beyond
    f3 = f1 & f2

    #f4 selects either days 30 through 60, OR any date in 2025 or beyond
    f4 = f3 | f4
    ```

    """

    def apply(self, df, col='DateTime'):
        idx = self.get_index(df, col)
        return df[idx].copy()

    def get_index(self, df, col='DateTime'):
        raise NotImplementedError("Don't call abstract base class directly")

    def __and__(self, other):
        return ComposableAnd(self, other)

    def __rand__(self, other):
        return self.__and__(other, self)

    def __or__(self, other):
        return ComposableOr(self, other)

    def __ror__(self, other):
        return self.__or__(other, self)


class DayOfYear(AbstractDateFilter):
    def __init__(self, start, end):
        self.start = start
        self.end = end

    def get_index(self, df, col='DateTime'):
        doy = df[col].dt.dayofyear
        idx = (self.start <= doy) & (doy < self.end)
        return idx

class MonthFilter(AbstractDateFilter):
    def __init__(self, months):
        """Jan is month 1"""
        self.months = months

    def get_index(self, df, col='DateTime'):
        idx = df[col].dt.month.isin(self.months)
        return idx



class YearFilter(AbstractDateFilter):
    def __init__(self, min_year=None, max_year=None):
        self.min = min_year or 1
        self.max = max_year or 9999

    def get_index(self, df, col='DateTime'):
        year = df[col].dt.year
        idx = (self.min <= year) & (year < self.max)
        return idx



class ComposableAnd(AbstractDateFilter):
    def __init__(self, f1: AbstractDateFilter, f2: AbstractDateFilter):
        self.filters = [f1, f2]

    def get_index(self, df, col='DateTime'):
        idx = np.ones(len(df), dtype=bool)
        for filt in self.filters:
            idx &= filt.get_index(df, col)
        return idx


class ComposableOr(AbstractDateFilter):
    def __init__(self, f1: AbstractDateFilter, f2: AbstractDateFilter):
        self.filters = [f1, f2]

    def get_index(self, df, col='DateTime'):
        idx = np.zeros(len(df), dtype=bool)
        for filt in self.filters:
            idx |= filt.get_index(df, col)

        return idx