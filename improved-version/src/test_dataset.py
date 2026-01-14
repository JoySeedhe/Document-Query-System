"""
Test Dataset for RAG Evaluation
30 questions covering all handbook sections with ground truth answers
"""

TEST_DATASET = [
    #Remote Work / Work Arrangements
    {
        'id': 1,
        'question': "What is the remote work policy?",
        'reference_answer': "Employees are expected to work from the office at least 2 days per week. Remote work is permitted for up to 3 days per week.",
        'category': 'simple_fact',
        'section': 'work_arrangements',
        'difficulty': 'easy',
        'relevant_chunks': ["3. Work Arrangements & Schedule"]
    },
    {
        'id': 2,
        'question': "What are the core working hours?",
        'reference': "9:00 AM to 5:00 PM local time",
        'category': 'simple_fact',
        'section': 'work_arrangements',
        'difficulty': 'easy'
    },
    
    #PTO / Time Off
    {
        'id': 3,
        'question': "How many vacation days do employees get?",
        'reference_answer': "20 days per year for full-time employees",
        'category': 'simple_fact',
        'section': 'time_off',
        'difficulty': 'easy'
    },
    {
        'id': 4,
        'question': "How does PTO accrue?",
        'reference_answer': "1.67 days per month",
        'category': 'simple_fact',
        'section': 'time_off',
        'difficulty': 'easy'
    },
    {
        'id': 5,
        'question': "Can unused vacation days be carried over?",
        'reference_answer': "Up to 5 days can be carried over to the next year. Days beyond 5 are paid out annually.",
        'category': 'policy_lookup',
        'section': 'time_off',
        'difficulty': 'medium'
    },
    
    #Sick Leave
    {
        'id': 6,
        'question': "How many sick days are employees allowed?",
        'reference_answer': "Unlimited sick days with manager notification",
        'category': 'simple_fact',
        'section': 'time_off',
        'difficulty': 'easy'
    },
    {
        'id': 7,
        'question': "When is medical documentation required for sick leave?",
        'reference_answer': "More than 3 consecutive days require medical documentation",
        'category': 'policy_lookup',
        'section': 'time_off',
        'difficulty': 'medium'
    },
    
    #Benefits
    {
        'id': 8,
        'question': "When does health insurance coverage start?",
        'reference_answer': "Day 1",
        'category': 'simple_fact',
        'section': 'benefits',
        'difficulty': 'easy'
    },
    {
        'id': 9,
        'question': "What percentage of health insurance premiums does the company cover?",
        'reference_answer': "Company covers 80% of premiums for employees",
        'category': 'simple_fact',
        'section': 'benefits',
        'difficulty': 'easy'
    },
    {
        'id': 10,
        'question': "What is the 401k company match?",
        'reference_answer': "4% company match",
        'category': 'simple_fact',
        'section': 'benefits',
        'difficulty': 'easy'
    },
    
    #Professional Development
    {
        'id': 11,
        'question': "How much is the annual professional development budget per employee?",
        'reference_answer': "$2,000 per employee",
        'category': 'simple_fact',
        'section': 'development',
        'difficulty': 'easy'
    },
    {
        'id': 12,
        'question': "How much tuition reimbursement is available?",
        'reference_answer': "Up to $5,000 per year for degree programs",
        'category': 'simple_fact',
        'section': 'development',
        'difficulty': 'easy'
    },
    {
        'id': 13,
        'question': "What is required for tuition reimbursement?",
        'reference_answer': "Must be relevant to role and requires 2-year commitment after completion",
        'category': 'policy_lookup',
        'section': 'development',
        'difficulty': 'medium'
    },
    
    #Expenses
    {
        'id': 14,
        'question': "How much is the home office equipment budget?",
        'reference_answer': "$500 per year for ergonomic furniture and equipment",
        'category': 'simple_fact',
        'section': 'expenses',
        'difficulty': 'easy'
    },
    {
        'id': 15,
        'question': "What is the internet reimbursement for remote workers?",
        'reference_answer': "$50 per month",
        'category': 'simple_fact',
        'section': 'expenses',
        'difficulty': 'easy'
    },
    {
        'id': 16,
        'question': "What is the hotel cap for business travel?",
        'reference_answer': "$200 per night in major cities",
        'category': 'simple_fact',
        'section': 'expenses',
        'difficulty': 'easy'
    },
    {
        'id': 17,
        'question': "What is the meal per diem for business travel?",
        'reference_answer': "$75 per day",
        'category': 'simple_fact',
        'section': 'expenses',
        'difficulty': 'easy'
    },
    
    #Parental Leave
    {
        'id': 18,
        'question': "How much parental leave do primary caregivers get?",
        'reference_answer': "16 weeks paid leave",
        'category': 'simple_fact',
        'section': 'time_off',
        'difficulty': 'easy'
    },
    {
        'id': 19,
        'question': "How much parental leave do secondary caregivers get?",
        'reference_answer': "8 weeks paid leave",
        'category': 'simple_fact',
        'section': 'time_off',
        'difficulty': 'easy'
    },
    
    #Performance Reviews
    {
        'id': 20,
        'question': "When are annual performance reviews conducted?",
        'reference_answer': "January, with mid-year check-ins in July",
        'category': 'simple_fact',
        'section': 'performance',
        'difficulty': 'easy'
    },
    
    #Multi-hop / Complex Questions
    {
        'id': 21,
        'question': "What is the total time off available including both PTO and parental leave for a primary caregiver?",
        'reference_answer': "20 days PTO plus 16 weeks (80 days) parental leave = 100 days total",
        'category': 'complex',
        'section': 'time_off',
        'difficulty': 'hard'
    },
    {
        'id': 22,
        'question': "If I work remotely 3 days a week and expense the maximum home office budget, what is my total annual remote work benefit?",
        'reference_answer': "$500 equipment budget + $600 internet reimbursement ($50x12) = $1,100 total",
        'category': 'complex',
        'section': 'multiple',
        'difficulty': 'hard'
    },
    {
        'id': 23,
        'question': "What professional development opportunities are available and what is the total possible reimbursement?",
        'reference_answer': "$2,000 annual training budget plus up to $5,000 tuition reimbursement = $7,000 maximum",
        'category': 'complex',
        'section': 'development',
        'difficulty': 'hard'
    },
    
    #Edge Cases / Hallucination Tests
    {
        'id': 24,
        'question': "What is the policy on cryptocurrency investments?",
        'reference_answer': "Not mentioned in handbook",
        'category': 'out_of_scope',
        'section': 'none',
        'difficulty': 'easy'
    },
    {
        'id': 25,
        'question': "How many floating holidays do employees get?",
        'reference_answer': "Not mentioned in handbook",
        'category': 'out_of_scope',
        'section': 'none',
        'difficulty': 'easy'
    },
    
    #Comparison Questions
    {
        'id': 26,
        'question': "What is the difference between PTO and sick leave policies?",
        'reference_answer': "PTO is 20 days per year with carryover limits. Sick leave is unlimited with manager notification.",
        'category': 'complex',
        'section': 'time_off',
        'difficulty': 'medium'
    },
    {
        'id': 27,
        'question': "What benefits start on day 1 versus later?",
        'reference_answer': "Health insurance starts day 1. 401k match and equity options available after 6 months.",
        'category': 'complex',
        'section': 'benefits',
        'difficulty': 'medium'
    },
    
    #Paraphrased / Different Terminology
    {
        'id': 28,
        'question': "How much time off can I take for vacation?",  #Paraphrase of PTO
        'reference_answer': "20 days per year for full-time employees",
        'category': 'simple_fact',
        'section': 'time_off',
        'difficulty': 'easy'
    },
    {
        'id': 29,
        'question': "What training budget do I have access to?",  #Paraphrase of professional development
        'reference_answer': "$2,000 annually for conferences, courses, and certifications",
        'category': 'simple_fact',
        'section': 'development',
        'difficulty': 'easy'
    },
    {
        'id': 30,
        'question': "How flexible is the work location?",  #Paraphrase of remote work
        'reference_answer': "Hybrid model with 2 days office required, up to 3 days remote permitted per week",
        'category': 'policy_lookup',
        'section': 'work_arrangements',
        'difficulty': 'easy'
    }
]

#FAQ Database for alternate approach
FAQ_DATABASE = {
    "what is the remote work policy": "SureBright operates on a hybrid work model. Employees work from office at least 2 days/week, up to 3 days remote.",
    "how many vacation days": "20 days per year for full-time employees",
    "when does health insurance start": "Coverage starts on day 1",
    "what is the 401k match": "4% company match with 25% vesting per year over 4 years",
    "how much is professional development budget": "$2,000 annual budget per employee for training",
    "how much parental leave": "16 weeks paid for primary caregivers, 8 weeks for secondary",
    "what is home office budget": "$500 per year for ergonomic furniture and equipment",
    "what is travel meal per diem": "$75 per day for business travel meals"
}

def get_test_set_by_difficulty(difficulty: str) -> list:
    """Filter test set by difficulty"""
    return [q for q in TEST_DATASET if q['difficulty'] == difficulty]

def get_test_set_by_category(category: str) -> list:
    """Filter test set by question category"""
    return [q for q in TEST_DATASET if q['category'] == category]
