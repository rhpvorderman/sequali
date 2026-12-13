# Copyright (C) 2023 Leiden University Medical Center
# This file is part of Sequali
#
# Sequali is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.
#
# Sequali is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with Sequali.  If not, see <https://www.gnu.org/licenses/

import array

from sequali import report_modules


def test_per_position_mean_quality_one_nuc():
    # https://github.com/rhpvorderman/sequali/issues/62
    # Would cause a divide by zero error
    module = report_modules.PerPositionMeanQualityAndSpread.from_phred_table_and_labels(
        array.array('Q', [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        ['1'],
        array.array('Q', [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        array.array('Q', [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    )
    assert module


def test_quality_percentile_legend_colors():
    # Each line needs a distinct legend swatch, also on the end-anchored plots.
    series = [
        ("top 1%", [40.0, 41.0]),
        ("top 5%", [35.0, 36.0]),
        ("mean", [25.0, 26.0]),
        ("bottom 5%", [15.0, 16.0]),
        ("bottom 1%", [10.0, 11.0]),
    ]
    module = report_modules.PerPositionMeanQualityAndSpread(
        ["1", "2"], series, series, series)
    plots = module.plots()
    colors = plots[0].config.style.colors[:len(series)]
    assert len(set(colors)) == len(series)
    for plot in plots[1:]:
        assert plot.config.style.colors[:len(series)] == colors
