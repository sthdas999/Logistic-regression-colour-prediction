import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import PartialDependenceDisplay

# Load dataset
df = pd.DataFrame({
    'wavelength': [600,450,720,380,510,550,400,630,700,530],
    'energy':     [2.07,2.76,1.72,3.26,2.43,2.25,3.10,1.97,1.77,2.34],
    'pH':         [7.0,4.0,6.5,2.0,5.5,7.5,6.8,3.0,5.8,7.0],
    'oxidation':  [2,6,2,3,2,3,2,5,2,7],
    'CFE':        [16700,21000,11500,22000,17000,19200,24000,14800,12500,20500],
    'colour':     ['Blue','Orange','Green','YellowBrown','Pink','Green','PalePink','Red','LightGreen','Purple']
})
df['class'] = df['colour'].astype('category').cat.codes
class_names = list(df['colour'].astype('category').cat.categories)

X = df[['wavelength','energy','pH','oxidation','CFE']]
y = df['class']

# Fit multinomial logistic regression
clf = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=2000)
clf.fit(X, y)

# Manual colour mapping
manual_colors = {
    'Blue':'blue', 'Orange':'orange', 'Green':'green',
    'YellowBrown':'saddlebrown','Pink':'magenta','PalePink':'pink',
    'Red':'red','LightGreen':'lightgreen','Purple':'purple'
}

fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

for ax, feature, xlabel in zip(axes, ['wavelength','pH','CFE'], ['Wavelength (nm)','Solution pH','Crystal-Field Energy (cm^-1)']):

    disp = PartialDependenceDisplay.from_estimator(clf, X, features=[feature], target=0, kind='average', ax=ax)
    ax = disp.axes_[0, 0]
    ax.clear()

    for cls_idx, cls_name in enumerate(class_names):
        disp_cls = PartialDependenceDisplay.from_estimator(clf, X, features=[feature], target=cls_idx, kind='average', ax=disp.axes_)
        line = disp_cls.axes_[0,0].get_lines()[-1]
        line.set_color(manual_colors.get(cls_name, 'grey'))
        line.set_label(cls_name)

    ax.set_xlabel(xlabel)
    if feature == 'wavelength':
        ax.set_ylabel('Predicted Probability')
    ax.set_title(f'{xlabel}')
    ax.legend(title='Colour Class')

plt.tight_layout()
plt.suptitle('Partial Dependence of Colour Probabilities on Nonparametric Predictors', y=1.02)
plt.show()
