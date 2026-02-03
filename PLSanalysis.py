import pandas as pd
import numpy as np



gene_expression_df = pd.read_csv(
    r'D:\data\1\CSM_gene\dgene.csv',
    index_col=0
)

t_value = pd.read_csv(
    r'D:\data\1\CSM_gene\t.csv',
    header=None
)
from scipy.stats import percentileofscore
from sklearn.cross_decomposition import PLSRegression
from sklearn.utils import resample
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

import numpy as np
import random
from sklearn.utils import resample

np.random.seed(1234)
random.seed(1234)


pls = PLSRegression(n_components = 15)


gene_expression_matrix = gene_expression_df.values


assert gene_expression_matrix.shape[0] == t_value.shape[0], \



pls.fit(gene_expression_matrix, t_value)


pls_loadings_all_components = pls.x_weights_


pls1_loadings = pls_loadings_all_components[:, 0]


n_permutations = 1000  
random_loadings = np.zeros((n_permutations, pls1_loadings.shape[0]))


for i in tqdm(range(n_permutations), desc="Permutation Test", ncols=100):

    shuffled_network_vector = np.random.permutation(t_value)
    pls.fit(gene_expression_matrix, shuffled_network_vector)
    random_loadings[i, :] = pls.x_weights_[:, 0]  


p_values = np.array([
    min(
        (100 - percentileofscore(random_loadings[:, j], pls1_loadings[j])) / 100,
        percentileofscore(random_loadings[:, j], pls1_loadings[j]) / 100
    )
    for j in range(pls1_loadings.shape[0])
])


n_bootstrap = 1000 # bootstrap
bootstrap_loadings = np.zeros((n_bootstrap, pls1_loadings.shape[0]))


for i in tqdm(range(n_bootstrap), desc="Bootstrap Resampling", ncols=100):

    sampled_matrix, sampled_network_vector = resample(gene_expression_matrix, t_value, replace=True, random_state=1234 + i)
    pls.fit(sampled_matrix, sampled_network_vector)
    bootstrap_loadings[i, :] = pls.x_weights_[:, 0]  


bootstrap_se = bootstrap_loadings.std(axis=0)


z_values = pls1_loadings / bootstrap_se


loadings_df = pd.DataFrame({
    'Gene': gene_expression_df.columns,
    'PLS1_Loading': pls1_loadings,
    'p_value': p_values,
    'Z_value': z_values
})


loadings_df['Absolute_Loading'] = loadings_df['PLS1_Loading'].abs()
ranked_genes_df = loadings_df.sort_values('Absolute_Loading', ascending=False).reset_index(drop=True)
ranked_genes_df['Rank'] = ranked_genes_df.index + 1

# Identify PLS1+ and PLS1- genes.
pls1_plus = ranked_genes_df[ranked_genes_df['PLS1_Loading'] > 0]
pls1_minus = ranked_genes_df[ranked_genes_df['PLS1_Loading'] < 0]


print(ranked_genes_df.head())


plt.figure(figsize=(10, 6))
plt.barh(ranked_genes_df['Gene'][:20], ranked_genes_df['Absolute_Loading'][:20], color='skyblue')
plt.xlabel('PLS1 Loading (Absolute Value)')
plt.ylabel('Gene')
plt.title('Top 20 Genes with Highest PLS1 Loadings')
plt.gca().invert_yaxis()  
plt.tight_layout()


plt.show()

output_csv = r'D:\data\1\CSM_gene\PLS1\pls1_result.csv'
ranked_genes_df.to_csv(output_csv, index=False)
print(f"PLS1  {output_csv}")


pls1_plus_csv = r'D:\data\1\CSM_gene\PLS1\significantTvalue_15component_PLS1+_genes.csv'
pls1_minus_csv = r'D:\data\1\CSM_gene\PLS1\significantTvalue_15component_PLS1-_genes.csv'

pls1_plus.to_csv(pls1_plus_csv, index=False)
pls1_minus.to_csv(pls1_minus_csv, index=False)

print(f"PLS1+  {pls1_plus_csv}")
print(f"PLS1-  {pls1_minus_csv}")

pls.fit(gene_expression_matrix, t_value)


brain_region_scores_pls1 = pls.x_scores_[:, 0]


brain_regions_df = pd.DataFrame({
    'Brain_Region': gene_expression_df.index,  
    'PLS1_Score': brain_region_scores_pls1
})


output_path = r'D:\data\1\CSM_gene\PLS1\significantTvalue_15component_PLS1_brain_region_results.csv' 
brain_regions_df.to_csv(output_path, index=False)


print(brain_regions_df.head())

brain_region_scores_pls1 = pls.x_scores_[:, 0]


brain_regions_df = pd.DataFrame({
    'Brain_Region': gene_expression_df.index,  
    'PLS1_Score': brain_region_scores_pls1
})



n_permutations = 10000  
random_scores = np.zeros((n_permutations, brain_region_scores_pls1.shape[0]))


for i in tqdm(range(n_permutations), desc="Permutation Test", ncols=100):

    shuffled_network_vector = np.random.permutation(t_value)
    pls.fit(gene_expression_matrix, shuffled_network_vector)
    random_scores[i, :] = pls.x_scores_[:, 0]  


p_values = np.array([
    min(
        (100 - percentileofscore(random_scores[:, j], brain_region_scores_pls1[j])) / 100,
        percentileofscore(random_scores[:, j], brain_region_scores_pls1[j]) / 100
    )
    for j in range(brain_region_scores_pls1.shape[0])
])


n_bootstrap = 10000
bootstrap_scores = np.zeros((n_bootstrap, brain_region_scores_pls1.shape[0]))


for i in tqdm(range(n_bootstrap), desc="Bootstrap Resampling", ncols=100):

    sampled_matrix, sampled_network_vector = resample(gene_expression_matrix, t_value, replace=True)
    pls.fit(sampled_matrix, sampled_network_vector)
    bootstrap_scores[i, :] = pls.x_scores_[:, 0]


bootstrap_se = bootstrap_scores.std(axis=0)


z_values = brain_region_scores_pls1 / bootstrap_se


brain_regions_df['p_value'] = p_values
brain_regions_df['Z_value'] = z_values


output_path = r'D:\data\1\CSM_gene\PLS1\significantTvalue_15component_PLS1_brain_region_pls1_results.csv'
brain_regions_df.to_csv(output_path, index=False)


print(brain_regions_df.head())

x_scores = pls.x_scores_
explained_variance = np.var(x_scores, axis=0)
explained_variance_ratio = explained_variance / explained_variance.sum()


cumulative_variance_ratio = np.cumsum(explained_variance_ratio)


plt.figure(figsize=(10, 6))
plt.plot(
    range(1, len(cumulative_variance_ratio) + 1),
    cumulative_variance_ratio,
    marker='o',
    markersize=8,
    color='skyblue',
    linestyle='-',
    linewidth=2.5
)
plt.xlabel('Number of PLS Component ', fontsize=14)
plt.ylabel('Cumulative Variance Explained', fontsize=14)
plt.title('Cumulative Variance Explained by PLS Components', fontsize=16, fontweight='bold')
plt.xticks(range(1, len(cumulative_variance_ratio) + 1))
plt.yticks(np.arange(0, 1.1, 0.1))
plt.grid(False)
plt.tight_layout()

output_path = r'D:\data\1\CSM_gene\PLS1\significantTvalue_15component_PLS1_ranked_genes_with_p_values_and_Z_LineChart_plot.pdf'
plt.savefig(output_path, format='pdf', dpi=600)

plt.show()

print(cumulative_variance_ratio)

x_scores = pls.x_scores_
explained_variance = np.var(x_scores, axis=0)
explained_variance_ratio = explained_variance / explained_variance.sum() * 100  


plt.figure(figsize=(10, 6))
plt.bar(range(1, len(explained_variance_ratio) + 1), explained_variance_ratio, color='skyblue')
plt.xlabel('PLS Component')
plt.ylabel('Percentage of Variance Explained (%)')
plt.title('Variance Explained by Each PLS Component')
plt.xticks(range(1, len(explained_variance_ratio) + 1))
plt.tight_layout()


plt.show()
save_path = r"D:\data\1\CSM_gene\PLS1"
import os

x_scores = pls.x_scores_
explained_variance = np.var(x_scores, axis=0)
explained_variance_ratio = explained_variance / explained_variance.sum() * 100


cumulative_variance_ratio = np.cumsum(explained_variance_ratio)


plt.figure(figsize=(10, 6))
plt.bar(range(1, len(explained_variance_ratio) + 1), explained_variance_ratio, color='skyblue')
plt.xlabel('PLS Component')
plt.ylabel('Percentage of Variance Explained (%)')
plt.title('Individual Variance Explained by Each PLS Component')
plt.xticks(range(1, len(explained_variance_ratio) + 1))
plt.tight_layout()
individual_variance_file = os.path.join(save_path, 'significantTvalue_15component_PLS3_individual_variance.pdf')
plt.savefig(individual_variance_file, format='pdf', dpi=300, bbox_inches='tight')
plt.close()


plt.figure(figsize=(10, 6))
plt.plot(range(1, len(cumulative_variance_ratio) + 1), cumulative_variance_ratio,
         marker='o', color='red', linestyle='-')
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Percentage of Variance Explained (%)')
plt.title('Cumulative Variance Explained by PLS Components')
plt.xticks(range(1, len(cumulative_variance_ratio) + 1))
plt.grid(True, linestyle='--', alpha=0.7)
plt.axhline(y=80, color='gray', linestyle='--', alpha=0.5)
plt.axhline(y=95, color='gray', linestyle='--', alpha=0.5)
plt.tight_layout()
cumulative_variance_file = os.path.join(save_path, 'significantTvalue_15component_PLS1_cumulative_variance.pdf')
plt.savefig(cumulative_variance_file, format='pdf', dpi=300, bbox_inches='tight')
plt.close()


import pandas as pd


data_dict = {
    'Component': range(1, len(explained_variance_ratio) + 1),
    'Individual_Variance_Explained(%)': explained_variance_ratio,
    'Cumulative_Variance_Explained(%)': cumulative_variance_ratio
}

df = pd.DataFrame(data_dict)


csv_file = os.path.join(save_path, 'significantTvalue_15component_PLS1_variance_explained.csv')
df.to_csv(csv_file, index=False)


print("complete")
print("1. individual_variance.pdf ")
print("2. cumulative_variance.pdf ")
print("3. pls_variance_explained.csv ")


print("\nCSV")
print(df.head())

lower_percentile = np.percentile(ranked_genes_df['Z_value'], 5)
upper_percentile = np.percentile(ranked_genes_df['Z_value'], 95)


pls1_plus_genes = ranked_genes_df[ranked_genes_df['Z_value'] >= upper_percentile]
pls1_minus_genes = ranked_genes_df[ranked_genes_df['Z_value'] <= lower_percentile]


print(f"PLS1+ Genes (Top 5%): {pls1_plus_genes.shape[0]}")
print(pls1_plus_genes[['Gene', 'Z_value']])
print(f"PLS1- Genes (Bottom 5%): {pls1_minus_genes.shape[0]}")
print(pls1_minus_genes[['Gene', 'Z_value']])


pls1_plus_output_path = r'D:\data\1\CSM_gene\PLS1\significantTvalue_15component_PLS1_ranked_genes_with_p_values_and_Z_PLS1+.csv'
pls1_plus_genes.to_csv(pls1_plus_output_path, index=False)


pls1_minus_output_path = r'D:\data\1\CSM_gene\PLS1\significantTvalue_15component_PLS1_ranked_genes_with_p_values_and_Z_PLS1-.csv'
pls1_minus_genes.to_csv(pls1_minus_output_path, index=False)

print(f"PLS1+ {pls1_plus_output_path}")
print(f"PLS1-  {pls1_minus_output_path}")


output_path = r'D:\data\1\CSM_gene\PLS1\significantTvalue_15component_PLS1_ranked_genes_with_p_values_and_Z.csv'
ranked_genes_df.to_csv(output_path, index=False)
print(f"结果已保存至 {output_path}")


plt.figure(figsize=(10, 6))
plt.hist(ranked_genes_df['Z_value'], bins=50, color='skyblue', edgecolor='black')
plt.title('Distribution of Z-values for PLS1 Genes')
plt.xlabel('Z-value')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams['font.family'] = 'Arial'


ranked_genes_df['neg_log10_p_value'] = -np.log10(ranked_genes_df['p_value'])


colors = ranked_genes_df.apply(
    lambda row: 'red' if row['Z_value'] >= 1 and row['p_value'] < 0.05
                else ('skyblue' if row['Z_value'] <= -1 and row['p_value'] < 0.05 else 'grey'),
    axis=1
)


edge_colors = ranked_genes_df.apply(
    lambda row: 'darkred' if row['Z_value'] >= 1 and row['p_value'] < 0.05
                else ('darkblue' if row['Z_value'] <= -1 and row['p_value'] < 0.05 else 'black'),
    axis=1
)


plt.figure(figsize=(6, 6))
plt.scatter(ranked_genes_df['Z_value'], ranked_genes_df['neg_log10_p_value'], c=colors, alpha=0.6, linewidths=1.5)
plt.axhline(-np.log10(0.05), color='black', linestyle='--', label='p = 0.05')
plt.axvline(1, color='orange', linestyle='--', label='PLS1+ Threshold')
plt.axvline(-1, color='green', linestyle='--', label='PLS1- Threshold')


x_min, x_max = int(ranked_genes_df['Z_value'].min()) - 1, int(ranked_genes_df['Z_value'].max()) + 1
plt.xticks(np.arange(x_min, x_max + 1, 1))


plt.xlabel('Z Value (PLS1 Loadings)', fontsize=14)
plt.ylabel('-log10(p Value)', fontsize=14)
plt.title('Volcano Plot of PLS1+ and PLS1- Genes', fontsize=16, fontweight='bold')
plt.legend()
plt.tight_layout()



output_path = r'D:\data\1\CSM_gene\PLS1\significantTvalue_15component_PLS1_ranked_genes_with_p_values_and_Z_volcano_plot.pdf'
plt.savefig(output_path, format='pdf', dpi=600)

plt.show()
print(f"{output_path}")