from re import L
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from regex import T
from scipy import stats

def plot_bar(df : pd.DataFrame, df2 : pd.DataFrame):
    means = [df.mean(), df2.mean()]
    sems = [df.sem(), df2.sem()]


    plt.bar(["animated", "inanimated"], means, yerr=sems, capsize=8)
    plt.xlabel('Neuron Index')
    plt.ylabel('Mean Response')
    plt.title('Mean Neural Responses with SEM')
    plt.savefig(f'A1.png')

def calculate_t(series):
    mean = series.mean()
    std = series.std(ddof=1)
    n = len(series)
        
    t = mean / (std / np.sqrt(n))
    return t

def paired_t_test(df1: pd.DataFrame, df2: pd.DataFrame):
    df1 = df1.reset_index(drop=True)
    df2 = df2.reset_index(drop=True)

    D = df1 - df2 
    t_statistic = calculate_t(D)
    
    dof = len(D) - 1
    p_value = 2 * (1 - stats.t.cdf(abs(t_statistic), df=dof))
    
    # Print or return results
    print(f"Paired T-Statistic: {t_statistic}")
    print(f"Degrees of Freedom: {dof}")
    print(f"P-Value: {p_value}")
    
    return t_statistic, p_value
def plot_difference(df1, df2):
    difference = df1.head(20) - df2.head(20)
    plt.bar( list(range(1,21)), difference.values)
    plt.xticks(list(range(1,21)))
    plt.xlabel('Neuron Index')
    plt.ylabel('Mean Response')
    plt.title('Mean Neural Responses by voxel (Animated - Inanimated)')
    plt.savefig(f'C1.png')  



datadf = pd.read_csv('NeuralResponses_S1.txt')
labeldf = pd.read_csv('CategoryVectors.txt')
datamean = datadf.mean(axis=1)

animatedf_voxel = datadf.where(labeldf['Var1'] == 1).dropna()
nonanimatedf_voxel = datadf.where(labeldf['Var1'] == 0).dropna()
voxelmean_animated = animatedf_voxel.mean(axis=0)
voxelmean_nonanimated = nonanimatedf_voxel.mean(axis=0)

animatedf = datamean.where(labeldf['Var1'] == 1).dropna()
nonanimatedf = datamean.where(labeldf['Var1'] == 0).dropna()
plot_difference(voxelmean_animated, voxelmean_nonanimated)
print(nonanimatedf.shape)
print(animatedf.shape)

# plot_bar(animatedf, nonanimatedf)

paired_t_test(animatedf, nonanimatedf)





