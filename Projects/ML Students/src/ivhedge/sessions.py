"""NYSE trading sessions, used to find the days missing from the source file."""

from __future__ import annotations

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)

# Full-day closures outside the regular schedule: Hurricane Sandy (2012) and the national day of
# mourning for George H. W. Bush (2018).
SPECIAL_CLOSURES = pd.DatetimeIndex(["2012-10-29", "2012-10-30", "2018-12-05"])


class NYSEHolidays(AbstractHolidayCalendar):
    """Regular full-day closures of the NYSE over the sample period (2010-2019)."""

    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25, observance=nearest_workday),
    ]


def nyse_sessions(start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DatetimeIndex:
    """NYSE trading sessions between two dates, both included."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    holidays = NYSEHolidays().holidays(start, end).union(SPECIAL_CLOSURES)
    return pd.bdate_range(start, end).difference(holidays)
