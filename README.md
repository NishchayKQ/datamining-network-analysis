# WhatsApp Social Network Clustering

A web mining case study that applies unsupervised machine learning (K-Means) to identify academic year cohorts (1st, 2nd, 3rd, and 4th-year students) purely based on their structural co-membership in shared WhatsApp groups. 

In large-scale social networks, explicit demographic labels are often masked due to privacy boundaries. This project demonstrates how mining a bipartite graph structure (Users to Groups) can infer missing labels and map community ecosystems without accessing text bodies, phone numbers, or personal messages.

## Dataset & Database Schema

The analysis uses a self-collected dataset scraped using a custom contact synchronization script and stored in a relational SQLite database (`whatsapp_db.sqlite`). 

The database consists of three relational tables:
1. `human`: `h_id` (Primary Key), `name`, `ph_no` (hidden for privacy)
2. `group`: `g_id` (Primary Key), `group_name`
3. `human_group_membership`: `h_id`, `g_id` (Composite Primary Key / Foreign Keys)

After filtering out background noise, the matrix captures **971 unique users** across **12 distinct WhatsApp groups** (ranging from official branch cohorts to lab groups and placement cells).

## Data Pipeline & Preprocessing

1. **Noise Reduction:** Group 13 (`IIITBH Students`), which contains the entire student body, was deliberately excluded from the query. Since nearly all users share this edge, it functions as a network "stop-word" that offers zero distinguishing variance and distorts distance calculations.
2. **Bipartite to Matrix Transformation:** Relational rows are pivoted into a binary User-Group Adjacency Matrix using `pd.crosstab`. Each row maps a single student, and each column represents a group dimension containing a binary value (`1` for active member, `0` otherwise). This resolves the issue where arbitrary numerical IDs distort distance bounds in K-Means.

## Methodology & Optimization

Since student-to-year mappings are entirely unlabeled, this is handled as an unsupervised problem. We implement **K-Means Clustering** to separate nodes into 4 distinct clusters corresponding to the 4 academic batches. 

To determine the clarity of the group structures, the algorithm is evaluated using the **Elbow Method (Inertia)** across a range of $k=1$ to $9$ clusters. Optimization and plotting are executed both on the raw 12-dimensional matrix and following **Principal Component Analysis (PCA)** for low-dimensional projections.

## Results & Visualizations

### 1. 12-Dimensional Analysis (Raw Features)

Testing the elbow drop across all 12 initial group dimensions:

![Elbow Plot 12 Dimensions](output_images/elbow_12_dimensions.png)

*The resulting cluster assignments projected over the feature space:*

![K-Means Clustering 12 Dimensions](output_images/clustering_12_dimensions.png)

### 2. Dimensionality Reduction (PCA)

To resolve sparsity and improve visual execution, PCA was applied to compress group membership coordinates into prominent principal components.

*Elbow verification after PCA projection:*

![Elbow Plot After PCA](output_images/elbow_after_pca.png)

*Final 4-cluster spatial layout following PCA compression:*

![Clustering Assignments After PCA](output_images/clustering_after_pca.png)
