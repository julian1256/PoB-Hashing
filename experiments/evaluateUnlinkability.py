'''
Implementation of the local and global unlinkability metrics for biometric template protection systems evaluation.
More details in:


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


def evaluateUnlinkability(matedScores, nonMatedScores, omega=1.0, nBins=-1,
                          figureTitle='Unlinkability analysis',
                          legendLocation='upper right',
                          figureFile=None):
    """
    Evaluate unlinkability from mated and non-mated linkage scores.

    Parameters
    ----------
    matedScores : np.ndarray
    nonMatedScores : np.ndarray
    omega : float, optional
    nBins : int, optional
        If -1, uses min(len(matedScores) / 10, 100).
    figureTitle : str, optional
    legendLocation : str, optional
    figureFile : str or None, optional
        If provided, saves the figure to this path.

    Returns
    -------
    Dsys : float
        The global unlinkability metric.
    """
    matedScores = numpy.asarray(matedScores) # mated-imposter 
    nonMatedScores = numpy.asarray(nonMatedScores) # imposter

    if nBins == -1:
        nBins = int(min(len(matedScores) / 10, 100))

    # define range of scores to compute D
    bin_edges = numpy.linspace(
        min(matedScores.min(), nonMatedScores.min()),
        max(matedScores.max(), nonMatedScores.max()),
        num=nBins + 1, endpoint=True
    )
    bin_centers = (bin_edges[1:] + bin_edges[:-1]) / 2

    # compute score distributions (normalised histogram)
    y1 = numpy.histogram(matedScores, bins=bin_edges, density=True)[0]
    y2 = numpy.histogram(nonMatedScores, bins=bin_edges, density=True)[0]

    # Compute LR and D
    LR = numpy.divide(y1, y2, out=numpy.ones_like(y1), where=y2 != 0)
    D = 2 * (omega * LR / (1 + omega * LR)) - 1
    D[omega * LR <= 1] = 0

    # Compute Dsys
    _trapz = getattr(numpy, "trapezoid", None) or numpy.trapz
    Dsys = _trapz(D * y1, bin_centers)

    if figureFile is not None:
        _plotUnlinkability(matedScores, nonMatedScores, bin_edges, bin_centers, D,
                           Dsys, figureTitle, legendLocation, figureFile)

    return float(Dsys)


def _plotUnlinkability(matedScores, nonMatedScores, bin_edges, bin_centers, D,
                       Dsys, figureTitle, legendLocation, figureFile):
    plt.clf()

    if sns is not None:
        sns.set_context("paper", font_scale=1.7, rc={"lines.linewidth": 2.5})
        sns.set_style("white")
        ax = sns.kdeplot(matedScores, fill=False, label='Mated',
                         color=sns.xkcd_rgb["medium green"])
        x1, y1 = ax.get_lines()[0].get_data()
        ax = sns.kdeplot(nonMatedScores, fill=False, label='Non-Mated',
                         color=sns.xkcd_rgb["pale red"], linewidth=5, linestyle='--')
        x2, y2 = ax.get_lines()[1].get_data()
        d_color = sns.xkcd_rgb["denim blue"]
    else:
        ax = plt.gca()
        grid = numpy.linspace(bin_edges[0], bin_edges[-1], 300)
        y1 = gaussian_kde(matedScores)(grid)
        y2 = gaussian_kde(nonMatedScores)(grid)
        ax.plot(grid, y1, label='Mated', color='#39ad48', linewidth=2.5)
        ax.plot(grid, y2, label='Non-Mated', color='#d9544d', linewidth=3.5, linestyle='--')
        d_color = '#3b5b92'

    ax2 = ax.twinx()
    lns3, = ax2.plot(bin_centers, D, label=r'$\mathrm{D}_{\leftrightarrow}(s)$',
                     color=d_color, linewidth=3.5)

    # print omega * LR = 1 lines
    index = numpy.where(D <= 0)
    if len(index[0]) > 0:
        ax.axvline(bin_centers[index[0][0]], color='k', linestyle='--')

    # Figure formatting
    ax.spines['top'].set_visible(False)
    ax.set_ylabel("Probability Density")
    ax.set_xlabel("Score")
    ax.set_title(r"%s, $\mathrm{D}_{\leftrightarrow}^{\mathit{sys}}$ = %.4f" % (figureTitle, Dsys), y=1.02)

    labs = [ax.get_lines()[0].get_label(), ax.get_lines()[1].get_label(), ax2.get_lines()[0].get_label()]
    lns = [ax.get_lines()[0], ax.get_lines()[1], lns3]
    ax.legend(lns, labs, loc=legendLocation)

    ax.set_ylim([0, max(max(y1), max(y2)) * 1.05])
    ax.set_xlim([bin_edges[0] * 0.98, bin_edges[-1] * 1.02])
    ax2.set_ylim([0, 1.1])
    ax2.set_ylabel(r'$\mathrm{D}_{\leftrightarrow}(s)$')

    plt.gcf().subplots_adjust(bottom=0.15)
    plt.gcf().subplots_adjust(left=0.15)
    plt.gcf().subplots_adjust(right=0.88)
    plt.savefig(figureFile)


######################################################################
### CLI entry point

def main():
    parser = argparse.ArgumentParser(description='Evaluate unlinkability for two given sets of mated and non-mated linkage scores.')
    parser.add_argument('matedScoresFile', help='filename for the mated scores', type=str)
    parser.add_argument('nonMatedScoresFile', help='filename for the non-mated scores', type=str)
    parser.add_argument('figureFile', help='filename for the output figure', type=str)
    parser.add_argument('--omega', help='omega value for the computations, if none provided, omega = 1', nargs='?', default=1., type=float)
    parser.add_argument('--nBins', help='number of bins for the computations, if none provided, nBins = min(length(matedScoresFile) / 10, 100)', nargs='?', default=-1, type=int)
    parser.add_argument('--figureTitle', help='title for the output figure', nargs='?', default='Unlinkability analysis', type=str)
    parser.add_argument('--legendLocation', help='legend location', nargs='?', default='upper right', type=str)

    args = parser.parse_args()
    matedScores = numpy.loadtxt(args.matedScoresFile)
    nonMatedScores = numpy.loadtxt(args.nonMatedScoresFile)

    Dsys = evaluateUnlinkability(
        matedScores, nonMatedScores,
        omega=args.omega,
        nBins=args.nBins,
        figureTitle=args.figureTitle,
        legendLocation=args.legendLocation,
        figureFile=args.figureFile
    )
    print(Dsys)


if __name__ == '__main__':
    main()
