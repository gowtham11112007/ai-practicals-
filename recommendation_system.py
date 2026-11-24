import math

# Collaborative Filtering Recommendation System
# Using user-based similarity (Pearson Correlation)

# Movie ratings by users (0 = not rated)
ratings = {
    'Alice': {'Avengers': 5, 'Titanic': 3, 'Inception': 4, 'Interstellar': 4, 'Joker': 2},
    'Bob':   {'Avengers': 4, 'Titanic': 2, 'Inception': 5, 'Interstellar': 5, 'Joker': 1},
    'Carol': {'Avengers': 2, 'Titanic': 5, 'Inception': 3, 'Interstellar': 2, 'Joker': 5},
    'Dave':  {'Avengers': 5, 'Titanic': 1, 'Inception': 4, 'Interstellar': 5, 'Joker': 2},
    'Eve':   {'Avengers': 3, 'Titanic': 4, 'Inception': 0, 'Interstellar': 3, 'Joker': 4},
}

def pearson_similarity(user1, user2):
    # Find movies both users have rated
    common = [m for m in ratings[user1] if ratings[user1][m] > 0 and ratings[user2].get(m, 0) > 0]
    if not common:
        return 0

    n = len(common)
    sum1  = sum(ratings[user1][m] for m in common)
    sum2  = sum(ratings[user2][m] for m in common)
    sum1_sq = sum(ratings[user1][m]**2 for m in common)
    sum2_sq = sum(ratings[user2][m]**2 for m in common)
    p_sum = sum(ratings[user1][m] * ratings[user2][m] for m in common)

    num = p_sum - (sum1 * sum2 / n)
    den = math.sqrt((sum1_sq - sum1**2/n) * (sum2_sq - sum2**2/n))
    if den == 0:
        return 0
    return num / den

def recommend(target_user, n_recommendations=3):
    # Find similarity between target and all other users
    similarities = {}
    for user in ratings:
        if user != target_user:
            similarities[user] = pearson_similarity(target_user, user)

    # Weighted sum of ratings from similar users
    weighted_sum = {}
    sim_total    = {}
    for user, sim in similarities.items():
        for movie, score in ratings[user].items():
            if ratings[target_user].get(movie, 0) == 0 and score > 0:
                weighted_sum[movie] = weighted_sum.get(movie, 0) + sim * score
                sim_total[movie]    = sim_total.get(movie, 0) + abs(sim)

    # Normalize
    recommendations = {}
    for movie in weighted_sum:
        if sim_total[movie] != 0:
            recommendations[movie] = weighted_sum[movie] / sim_total[movie]

    # Sort by predicted rating
    sorted_recs = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
    return sorted_recs[:n_recommendations]

print("Collaborative Filtering Recommendation System")
print("===============================================")
print("\nUser Similarity Scores:")
users = list(ratings.keys())
for i in range(len(users)):
    for j in range(i+1, len(users)):
        sim = pearson_similarity(users[i], users[j])
        print(f"  {users[i]} <-> {users[j]}: {sim:.4f}")

print("\nRecommendations for Eve (who hasn't rated Inception):")
recs = recommend('Eve')
for movie, score in recs:
    print(f"  {movie}: Predicted Rating = {score:.2f}")
