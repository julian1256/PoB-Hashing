'''
Implementation of the revocability evaluation for biometric template protection systems.
Based on the framework from:

[TIFS18] M. Gomez-Barrero, J. Galbally, C. Rathgeb, C. Busch, "General Framework to Evaluate Unlinkability
in Biometric Template Protection Systems", in IEEE Trans. on Informations Forensics and Security, vol. 3, no. 6, pp. 1406-1420, June 2018

Please remember to reference article [TIFS18] on any work made public, whatever the form,
based directly or indirectly on these metrics.
'''

__author__ = "Marta Gomez-Barrero"
__copyright__ = "Copyright (C) 2017 Hochschule Darmstadt"
__license__ = "License Agreement provided by Hochschule Darmstadt (https://github.com/dasec/unlinkability-metric/blob/master/hda-license.pdf)"
__version__ = "2.0"

import numpy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
try:
    import seaborn as sns
except ImportError:
    sns = None
import argparse


def evaluateRevocability(matedScores, nonMatedScores, genMatedScores,
                         nBins=-1,
                         figureTitle='Revocability analysis',
                         legendLocation='upper right',
                         figureFile=None):
    """
    Evaluate revocability from mated-imposter, imposter and genuine linkage scores.

    Parameters
    ----------
    matedScores : np.ndarray
        Scores between templates from the same identity with different auxiliary data (mated-imposter).
    nonMatedScores : np.ndarray
        Scores between templates from different identities (imposter).
    genMatedScores : np.ndarray
        Genuine scores (same identity, same auxiliary data). Values equal to 1 are removed.
    nBins : int, optional
        If -1, uses min(len(matedScores) / 10, 100).
    figureTitle : str, optional
    legendLocation : str, optional
    figureFile : str or None, optional
        If provided, saves the figure to this path.

    Returns
    -------
    dict
        Empty dict (reserved for future metrics).
    """
    matedScores = numpy.asarray(matedScores) # mated-imposter
    nonMatedScores = numpy.asarray(nonMatedScores) # imposter
    genMatedScores = numpy.asarray(genMatedScores) # genuine

    # remove value 1 coz they are from same samples
    genMatedScores = genMatedScores[genMatedScores != 1]

    if nBins == -1:
        nBins = int(min(len(matedScores) / 10, 100))

    # define range of scores to compute D
    bin_edges = numpy.linspace(
        min(matedScores.min(), nonMatedScores.min(), genMatedScores.min()),
        max(matedScores.max(), nonMatedScores.max(), genMatedScores.max()),
        num=nBins + 1, endpoint=True
    )
    bin_centers = (bin_edges[1:] + bin_edges[:-1]) / 2

    # compute score distributions (normalised histogram)
    y1 = numpy.histogram(matedScores, bins=bin_edges, density=True)[0]
    y2 = numpy.histogram(nonMatedScores, bins=bin_edges, density=True)[0]
    y3 = numpy.histogram(genMatedScores, bins=bin_edges, density=True)[0]

    if figureFile is not None:
        _plotRevocability(matedScores, nonMatedScores, genMatedScores,
                          bin_edges, bin_centers, y1, y2, y3,
                          figureTitle, legendLocation, figureFile)

    return {}


def _plotRevocability(matedScores, nonMatedScores, genMatedScores,
                      bin_edges, bin_centers, y1, y2, y3,
                      figureTitle, legendLocation, figureFile):
    plt.clf()

    if sns is not None:
        sns.set_context("paper", font_scale=1.7, rc={"lines.linewidth": 2.5})
        sns.set_style("white")
        ax = sns.kdeplot(matedScores, fill=False, label='Mated-impostor',
                         color=sns.xkcd_rgb["medium green"], linewidth=3)
        _x1, _y1 = ax.get_lines()[0].get_data()
        ax = sns.kdeplot(nonMatedScores, fill=False, label='Impostor',
                         color=sns.xkcd_rgb["pale red"], linewidth=3, linestyle='--')
        _x2, _y2 = ax.get_lines()[1].get_data()
        ax = sns.kdeplot(genMatedScores, fill=False, label='Genuine',
                         color=sns.xkcd_rgb["black"], linewidth=3, linestyle='-.')
        _x3, _y3 = ax.get_lines()[2].get_data()
    else:
        ax = plt.gca()
        grid = numpy.linspace(bin_edges[0], bin_edges[-1], 300)
        _y1 = gaussian_kde(matedScores)(grid)
        _y2 = gaussian_kde(nonMatedScores)(grid)
        _y3 = gaussian_kde(genMatedScores)(grid)
        ax.plot(grid, _y1, label='Mated-impostor', color='#39ad48', linewidth=3)
        ax.plot(grid, _y2, label='Impostor', color='#d9544d', linewidth=3, linestyle='--')
        ax.plot(grid, _y3, label='Genuine', color='#000000', linewidth=3, linestyle='-.')

    # Figure formatting
    ax.spines['top'].set_visible(False)
    ax.set_ylabel("Probability Density")
    ax.set_xlabel("Score")
    ax.set_title("%s" % (figureTitle,), y=1.02)

    labs = [ax.get_lines()[0].get_label(), ax.get_lines()[1].get_label(), ax.get_lines()[2].get_label()]
    lns = [ax.get_lines()[0], ax.get_lines()[1], ax.get_lines()[2]]
    ax.legend(lns, labs, loc=legendLocation)

    ax.set_ylim([0, max(max(_y1), max(_y2), max(_y3)) * 1.05])
    ax.set_xlim([bin_edges[0] * 0.98, bin_edges[-1] * 1.02])

    plt.gcf().subplots_adjust(bottom=0.15)
    plt.gcf().subplots_adjust(left=0.15)
    plt.gcf().subplots_adjust(right=0.88)
    plt.savefig(figureFile)


######################################################################
### CLI entry point

def main():
    parser = argparse.ArgumentParser(description='Evaluate revocability for three given sets of linkage scores.')
    parser.add_argument('matedScoresFile', help='filename for the mated-imposter scores', type=str)
    parser.add_argument('nonMatedScoresFile', help='filename for the imposter scores', type=str)
    parser.add_argument('genMatedScoresFile', help='filename for the genuine scores', type=str)
    parser.add_argument('figureFile', help='filename for the output figure', type=str)
    parser.add_argument('--nBins', help='number of bins for the computations, if none provided, nBins = min(length(matedScoresFile) / 10, 100)', nargs='?', default=-1, type=int)
    parser.add_argument('--figureTitle', help='title for the output figure', nargs='?', default='Revocability analysis', type=str)
    parser.add_argument('--legendLocation', help='legend location', nargs='?', default='upper right', type=str)

    args = parser.parse_args()
    matedScores = numpy.loadtxt(args.matedScoresFile)
    nonMatedScores = numpy.loadtxt(args.nonMatedScoresFile)
    genMatedScores = numpy.loadtxt(args.genMatedScoresFile)

    evaluateRevocability(
        matedScores, nonMatedScores, genMatedScores,
        nBins=args.nBins,
        figureTitle=args.figureTitle,
        legendLocation=args.legendLocation,
        figureFile=args.figureFile
    )


if __name__ == '__main__':
    main()
