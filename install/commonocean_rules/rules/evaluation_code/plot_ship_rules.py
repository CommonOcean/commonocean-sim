import numpy as np
import matplotlib
import matplotlib.pyplot

matplotlib.use("pgf")
matplotlib.rcParams.update({
    "pgf.texsystem": "pdflatex",
    'font.family': 'serif',
    'font.serif': "Times",
    'text.usetex': True,
    'pgf.rcfonts': False,
    "font.size": 14,
})

matplotlib.pyplot.rcParams["savefig.format"] = 'pgf'

Florida = 100 *np.array([358, 363, 360, 364, 364, 364, 357]) / (364)
MiddleEast = 100 *np.array([440, 446, 443, 447, 446, 447, 437])/ 447
UpperWest = 100 *np.array([478, 486, 485, 487, 486, 487, 477]) / 487


#bars =['$R_1$', '$R_2$', '$R_3$', '$R_4$', '$R_5$', '$R_6$', 'all']
bars = ['Safe distance', 'Safe speed', 'Crossing', 'Head-on', 'Overtake', 'Stand-on vessel', r'\textbf{{{}}}'.format('All rules')]
y_pos = np.arange(len(bars))
width = 0.2


fig, ax = matplotlib.pyplot.subplots()
fig.set_figheight(3.5)
rects1 = ax.barh(y_pos - 3*width/2, Florida, width, label='Florida', color='#0065bd')
rects2 = ax.barh(y_pos - width/2, MiddleEast, width, label='Middle East Coast', color='#c0c0c0')
rects3 = ax.barh(y_pos + width/2, UpperWest, width, label='Upper West Coast', color='#003359')

# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_xlabel('Rule compliance of vessels [\%]')
ax.set_xlim([80, 102])
ax.set_yticks(y_pos)
ax.set_yticklabels(bars)
ax.axvline(x=100, color='black', linestyle='--')
ax.invert_yaxis()
ax.legend(handles=[rects1, rects2, rects3], bbox_to_anchor= (-0.3, 1.03, 1.3, .1),loc=3, ncol=4, mode="expand", borderaxespad=0.0, fontsize = 12)


fig.tight_layout()

matplotlib.pyplot.savefig('rule_evaluation')
