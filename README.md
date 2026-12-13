# Reinforcement Learning-Based Movie Recommender System

A two-stage recommendation architecture that combines an offline candidate-generation and ranking pipeline with an online contextual bandit that adapts recommendations to a user's current browsing session.

## Motivation

Movie platforms contain large catalogs, and a user's interests can change during a browsing session. A recommender based only on static profiles or long-term interaction history may not react quickly to these short-term changes.

This project separates long-term candidate retrieval from real-time session personalization.

## Architecture

```text
Historical user and movie data
          |
          v
Offline candidate generation
(SVD++ + NCF + content similarity + item-item CF)
          |
          v
LightGBM LambdaRank
          |
          v
Top 400 candidate movies
          |
          v
Online Hybrid LinUCB contextual bandit
          |
          v
Top 5 session-aware recommendations
          |
          v
User interactions update the online agent
```

The offline stage runs in batch (described as nightly in the report). The online layer re-ranks the 400 candidates using live session signals and is designed for a response time below 5 ms.

## Offline recommendation pipeline

Candidate generation combines several approaches:

| Component | Role |
|---|---|
| SVD++ | Learns preferences from historical interactions |
| Neural Collaborative Filtering (NCF) | Learns user–item interaction patterns |
| Content similarity | Finds movies with similar content and metadata |
| Item-item collaborative filtering | Uses items frequently interacted with together |
| Popularity fallback | Helps ensure a sufficient candidate pool |

The report gives the following weights for new users: SVD++ 0.20, NCF 0.20, content similarity 0.40, and item-item collaborative filtering 0.20. As users accumulate at least 10 interactions, the system increases the influence of collaborative methods.

The candidates are then re-ranked using **LightGBM LambdaRank**. Ranking features include recommendation scores and agreement, difference, and combined-score signals from the underlying recommenders.

The offline evaluation uses users not seen during training. Reported values include:

- Recall@400: approximately 0.75–0.85.
- Top-10 Hit Rate: 0.32.

## Online session personalization

The online component uses a **Hybrid LinUCB contextual bandit**. The report motivates this choice because sessions are short, feedback is immediate, and persistent session history is not assumed. Deep RL methods such as DQN were considered less suitable given the limited session data and large action space.

The context includes:

- A 64-dimensional embedding summarizing movies clicked during the current session.
- A 64-dimensional embedding of the latest search query.
- Normalized click count.
- Normalized favorite/watchlist count.
- Average dwell-time score.
- Time since session start.

The report describes compressing movie representations to 64 dimensions using Truncated SVD.

### Reward design

| User action | Reward |
|---|---:|
| Movie shown but ignored | 0.0 |
| Movie clicked | +1.0 |
| Click with dwell time over 10 seconds | +1.5 |
| Added to watchlist | +2.0 |
| Added to favorites | +3.0 |

### LinUCB scoring

For a candidate movie with feature vector \(x_a\), the agent combines an estimated reward with an uncertainty bonus:

\[
\text{score}(a)=\theta^T x_a+\alpha\sqrt{x_a^T A^{-1}x_a}
\]

The report uses \(\alpha=1.0\). After observing reward \(r\), the online parameters are updated:

\[
A \leftarrow A+x_ax_a^T,\qquad b \leftarrow b+r x_a,\qquad \theta=A^{-1}b
\]

The online agent ranks the 400 candidates and returns the top five.

## Offline/online blending

To avoid allowing an immature online model to dominate at the beginning of a session, the system blends the offline score and online UCB score:

\[
\text{final score}=(1-\beta)\,\text{offline score}+\beta\,\text{online UCB score}
\]

The report defines:

\[
\beta=\min(0.95,\;0.2+0.15\times\text{number of session events})
\]

Thus, the online component gradually receives more influence as session interactions accumulate.

## Explored methods

The report documents experiments with popularity ranking, SVD collaborative filtering, ε-greedy, UCB1, Thompson Sampling, LinUCB, DQN, Actor-Critic, CQL (with raw features and SVD), and DDPG.

Offline ranking metrics include Precision@K, Recall@K, NDCG@K, and catalog coverage. The report identifies LinUCB as the strongest Phase I contextual method, with Precision@10 of approximately 0.094.

## Limitations and future work

The online model stores session information in local memory, and session knowledge is lost when the user leaves. Movie embeddings are fixed and may need periodic updates. The report also notes that early-session recommendations can be affected by limited or low-quality movie metadata.

Potential next steps include persistent session infrastructure, cross-session learning where appropriate, and periodic embedding updates.

## Project details

- **Project:** Reinforcement Learning-Based Movie Recommender System
- **Dataset used for algorithm experiments:** MovieLens
- **Team project:** Khiri Billel, Aissat Imane, Ameziane Yani, Mazrou Rayane, and Bouazzouni Mohamed Amine

The report does not specify a complete software dependency list or reproducible installation procedure. Add those from the actual source repository rather than assuming package versions.
