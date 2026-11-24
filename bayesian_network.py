# Bayesian Network for modeling probabilistic relationships
# Example: Diagnosis of a patient (Flu, Fever, Headache)
#
# Network structure:
#   Flu --> Fever
#   Flu --> Headache
#   Fever --> Headache

# Prior probability of Flu
P_Flu = {'yes': 0.3, 'no': 0.7}

# Conditional Probability Tables (CPTs)

# P(Fever | Flu)
P_Fever_given_Flu = {
    'yes': {'yes': 0.9, 'no': 0.1},   # P(Fever=yes | Flu=yes), P(Fever=no | Flu=yes)
    'no':  {'yes': 0.2, 'no': 0.8},   # P(Fever=yes | Flu=no),  P(Fever=no | Flu=no)
}

# P(Headache | Flu, Fever)
P_Headache_given_Flu_Fever = {
    ('yes', 'yes'): {'yes': 0.95, 'no': 0.05},
    ('yes', 'no'):  {'yes': 0.80, 'no': 0.20},
    ('no',  'yes'): {'yes': 0.60, 'no': 0.40},
    ('no',  'no'):  {'yes': 0.10, 'no': 0.90},
}

def compute_joint(flu, fever, headache):
    p_flu      = P_Flu[flu]
    p_fever    = P_Fever_given_Flu[flu][fever]
    p_headache = P_Headache_given_Flu_Fever[(flu, fever)][headache]
    return p_flu * p_fever * p_headache

def marginal_p_flu_given_headache(headache_obs):
    # P(Flu=yes | Headache=obs) using Bayes theorem
    p_flu_yes = sum(compute_joint('yes', fever, headache_obs) for fever in ['yes','no'])
    p_flu_no  = sum(compute_joint('no',  fever, headache_obs) for fever in ['yes','no'])
    total     = p_flu_yes + p_flu_no
    return p_flu_yes / total, p_flu_no / total

print("Bayesian Network - Medical Diagnosis")
print("======================================")
print("Network: Flu --> Fever --> Headache")
print("         Flu ---------> Headache\n")

print("Joint Probability Table P(Flu, Fever, Headache):")
print(f"{'Flu':<8} {'Fever':<8} {'Headache':<12} {'Joint P'}")
print("-" * 42)
for flu in ['yes', 'no']:
    for fever in ['yes', 'no']:
        for headache in ['yes', 'no']:
            jp = compute_joint(flu, fever, headache)
            print(f"{flu:<8} {fever:<8} {headache:<12} {jp:.4f}")

print("\nInference: P(Flu | Headache = yes)")
p_yes, p_no = marginal_p_flu_given_headache('yes')
print(f"  P(Flu=yes | Headache=yes) = {p_yes:.4f} ({p_yes*100:.1f}%)")
print(f"  P(Flu=no  | Headache=yes) = {p_no:.4f} ({p_no*100:.1f}%)")
print(f"  Diagnosis: {'Flu likely' if p_yes > 0.5 else 'Flu unlikely'}")

print("\nInference: P(Flu | Headache = no)")
p_yes, p_no = marginal_p_flu_given_headache('no')
print(f"  P(Flu=yes | Headache=no) = {p_yes:.4f} ({p_yes*100:.1f}%)")
print(f"  P(Flu=no  | Headache=no) = {p_no:.4f} ({p_no*100:.1f}%)")
print(f"  Diagnosis: {'Flu likely' if p_yes > 0.5 else 'Flu unlikely'}")
