#!/usr/bin/env python
# coding: utf-8

# # Step 1 – Context and Scope
# 
# ### 1.1 Project Context
# 
# A supply chain covers procurement, production and distribution of goods. What happens after delivery, namely whether the customer is satisfied, shows how well the whole chain works. Customers write about late or lost parcels, damaged or faulty items, refunds, returns and customer service. These comments help a company find design, quality and delivery problems.
# 
# Reading thousands of reviews by hand is slow, so companies often check only a sample. This project uses text analysis and machine learning to read all reviews and summarise what customers say.
# 
# ### 1.2 Objectives
# 
# 1. **Predict the star rating (1 to 5)** from the text of a review.
# 2. **Find the main complaint topics** in low-rated reviews (1 to 2 stars), such as refunds, defects and customer service, without labelling them by hand.
# 
# For each result, I will state what a retailer could change.
# 
# ### 1.3 Dataset
# 
# - **Source:** Kaggle, "Trustpilot Reviews 123k"
# - **Size:** 123,181 reviews from 1,680 companies in 22 categories
# - **Collected:** Between 19 December 2024 and 7 January 2025, from Trustpilot UK
# - **Columns:** `category`, `company`, `description`, `title`, `review`, `stars`
# - **Language:** Mostly English
# 
# Nine categories related to physical goods and product supply chains were selected: Shopping & Fashion, Electronics & Technology, Home & Garden, Food, Beverages & Tobacco, Construction & Manufacturing, Animals & Pets, Beauty & Well-being, Hobbies & Crafts and Sports.
# 
# After inspecting the companies, only product-based businesses were retained. Service-based, mixed and unclear businesses were excluded.
# 
# The final dataset contains 33,396 reviews from 435 companies across nine categories.
# 
# ### 1.4 Scope and Limits
# 
# **In scope:**
# - Star rating prediction
# - Complaint topic identification
# 
# **Out of scope:**
# 
# - **Company replies:** The dataset does not contain company replies.
# - **Delivery times:** There are no order or delivery dates available.
# - **Name and place detection:** The company is already known, so detecting names and places is unnecessary for this project.
# 
# **Known limits:**
# 
# - No review dates, so changes over time cannot be studied.
# - About 100 reviews per company at most, so large companies are not over-represented.
# - Only UK-based reviews are included.
# - Reviewers tend to be very happy or very unhappy, so the ratings may not reflect all customers.
# 
# ### 1.5 Key Terms
# 
# - **TF-IDF:** Turns text into numbers by giving more weight to words that are frequent in a review but rare overall.
# - **Topic Modelling (NMF):** Finds groups of words that often appear together, which we interpret as topics.
# - **Class Imbalance:** Some star ratings have many more reviews than others, which can mislead a machine learning model.

#   
# # Step 2 – Exploratory Data Analysis
# 
# ### 2.1 Load the Dataset and Perform Basic Checks
# 
# The first step is to load the original Trustpilot dataset and inspect its general structure.
# 
# The initial checks will help us understand the dataset before applying any filters or cleaning operations.
# 
# The following aspects will be examined:
# 
# - Number of rows and columns.
# - Column names and data types.
# - First and last records.
# - Missing values in each column.
# - Exact duplicate rows.
# - Number of unique companies and categories.
# - Distribution of star ratings.
# 
# At this stage, no rows or columns will be removed, and no text preprocessing will be performed. The original dataset will be preserved for further analysis.

# In[1]:


import pandas as pd

# Display settings: keep outputs readable
pd.set_option("display.max_rows", 30)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", 60)
pd.set_option("display.width", 200)

df = pd.read_csv("trustpilot_reviews_2005.csv")

print(df.shape)                       # rows and columns
print(df.dtypes)                      # data type per column
print(df.isna().sum())                # empty values per column
print("Exact duplicate rows:", df.duplicated().sum())  # repeated reviews
df.head(3)


# ### 2.2 Initial Dataset Inspection
# 
# The dataset contains 123,181 rows and 6 columns. The five text columns (`category`, `company`, `description`, `title` and `review`) have string data types, while `stars` is stored as an integer.
# 
# The initial quality checks show:
# 
# - No missing values were detected in any column.
# - No exact duplicate rows were found.
# - All six expected columns are present.
# 
# The dataset is therefore structurally complete based on these initial checks. However, further exploration is required to identify potential issues such as very short reviews, unusual text lengths, language differences and rating distribution.

# In[2]:


print("Number of unique companies:", df["company"].nunique())

print("Number of unique categories:", df["category"].nunique())

print("\nReviews per category:")
display(df["category"].value_counts())


# ### 2.3 Inspecting Dataset Columns
# 
# Before applying any filters, the dataset columns are examined to understand the information available and how each field can support the project.
# 
# The dataset contains six columns:
# 
# - **category:** The industry or business category assigned to a company.
# - **company:** The name of the company that received the review.
# - **description:** The company description, providing information about its business activities.
# - **title:** The review headline written by the customer.
# - **review:** The customer's detailed review text.
# - **stars:** The rating given by the customer, ranging from 1 to 5.
# 
# The category and company columns will help identify businesses relevant to physical goods. The description column can provide additional context about each company's main activity.
# 
# The title and review columns will be used later for text analysis, while the stars column will serve as the target variable for rating prediction.
# 
# At this stage, no categories, companies or reviews are removed. The purpose is to understand the available information before making filtering decisions.

# ### 2.4 Category and Company Overview
# 
# The dataset contains 1,680 unique companies across 22 categories.
# 
# The number of reviews per category ranges from 5,117 to 6,365. The distribution is relatively balanced, with no single category dominating the dataset.
# 
# For this project, we are consedering categories related to physical goods will be selected. This will narrow the analysis to customer experiences that are more directly connected to product quality, purchasing, delivery, returns and refunds.

# In[3]:


# Examine unique company descriptions within each category

for category in sorted(df["category"].unique()):
    print(f"\nCATEGORY: {category}")

    descriptions = (
        df.loc[df["category"] == category, "description"]
        .dropna()
        .drop_duplicates()
        .str[:120]            # shorten long descriptions
    )

    # Show 3 example descriptions per category
    display(descriptions.head(3).to_frame(name="Company Description"))

# Summarise the dataset by category

category_summary = (
    df.groupby("category")
    .agg(
        total_reviews=("review", "count"),
        unique_companies=("company", "nunique"),
        unique_descriptions=("description", "nunique")
    )
    .sort_values("total_reviews", ascending=False)
)

display(category_summary)    


# ### 2.5 Category Selection and Exclusion
# 
# The original dataset contains 123,181 reviews across 22 categories and 1,680 companies.
# 
# The project focuses on customer satisfaction in physical-goods supply chains, particularly purchasing, product quality, delivery, returns and refunds.
# 
# After reviewing the nature of the businesses represented in the categories, nine categories were selected for further analysis and thirteen were excluded.
# 
# #### a. Selected Categories
# 
# The following nine categories were retained because they contain businesses related to physical products and their supply chains.
# 
# | Category | Reason for Selection |
# |---|---|
# | Shopping & Fashion | Online retail businesses selling physical goods that are shipped and returned. |
# | Electronics & Technology | Includes physical goods, although phone networks, repair services and software businesses must be filtered out. |
# | Home & Garden | Includes furniture, plants and tools. Some installation service providers must be removed. |
# | Food, Beverages & Tobacco | Includes businesses delivering food and beverages directly to customers. |
# | Construction & Manufacturing | Contains tool and building-supply retailers, although builders and service providers must be excluded. |
# | Animals & Pets | Includes pet food and supplies, but veterinary businesses must be removed. |
# | Beauty & Well-being | Includes cosmetics and supplements, but clinics and salons must be excluded. |
# | Hobbies & Crafts | Includes craft supplies, musical instruments and models. Psychics and ticket sellers must be removed. |
# | Sports | Includes sports equipment retailers, while clubs and training classes must be excluded. |
# 
# #### b. Excluded Categories
# 
# The following thirteen categories were excluded because they primarily represent services or contain relatively few businesses relevant to the physical-goods supply chain focus.
# 
# | Category | Reason for Exclusion |
# |---|---|
# | Vehicles & Transportation | Mainly includes ferries, garages and car-buying businesses. Parts and tyre shops exist, but they represent a relatively small proportion. |
# | Media & Publishing | Contains a mixture of record and book shops, software businesses and streaming services. |
# | Health & Medical | Mainly consists of clinics, dentists and online doctors. Only a few suppliers, such as dental supply businesses, are relevant. |
# | Business Services | Primarily includes payroll, company formation and survey businesses, with only a few trade suppliers. |
# | Events & Entertainment | Mainly includes theatres, ticket providers, party services and psychics. |
# | Home Services | Primarily consists of cleaners, handymen and locksmiths, with only a few product manufacturers. |
# | Money & Insurance | Mainly represents banking, loans and money transfer services. |
# | Education & Training | Primarily includes courses, driving lessons and tutoring services. |
# | Utilities | Mainly consists of energy and water services. Although gas bottles and fuel businesses exist, there are too few to form a meaningful product-based group. |
# | Travel & Vacation | Mainly includes hotels, airlines and travel agencies. |
# | Restaurants & Bars | Primarily represents meals consumed on-site, with only a few meal-delivery businesses. |
# | Public & Local Services | Mainly includes housing associations, training and childcare services. |
# | Legal Services & Government | Primarily consists of solicitors, conveyancing and immigration services. |

# In[4]:


goods = [
    "Shopping & Fashion",
    "Electronics & Technology",
    "Home & Garden",
    "Food, Beverages & Tobacco",
    "Construction & Manufacturing",
    "Animals & Pets",
    "Beauty & Well-being",
    "Hobbies & Crafts",
    "Sports"
]

df_selected = df[df["category"].isin(goods)].copy()

print("Selected dataset shape:", df_selected.shape)
print("Number of categories:", df_selected["category"].nunique())


# ### 2.6 Company Inspection: Keyword-Based Classification
# 
# The selected nine categories contain businesses with different business models. Although the categories are relevant to physical products and supply chains, some companies provide services rather than selling physical goods.
# 
# To identify these businesses, we will inspect the company descriptions using a keyword-based approach.
# 
# #### Step 1: Initial keyword-based classification
# We will define an initial list of product-related and service-related keywords. These keywords will be searched in the company descriptions to identify possible product-based, service-based, mixed and unclear businesses.
# 
# #### Step 2: Inspection of unclear companies
# After the initial classification, we will examine companies classified as "Unclear". Their descriptions will be reviewed to identify additional terms that may indicate product-based or service-based activities.
# 
# #### Step 3: Keyword refinement and reclassification
# Based on the manual inspection, we will update the keyword lists with relevant terms found in the company descriptions. We will then run the classification again and compare the results.
# 
# The keyword-based classification is an initial screening method. Companies classified as "Mixed" or "Unclear" may require further manual review before any final inclusion or exclusion decision is made.

# In[5]:


# Step 1: Define the initial product-related and service-related keywords

product_keywords = [
    "shop", "store", "retail", "retailer", "products",
    "equipment", "clothing", "furniture", "supplies",
    "accessories", "manufacturer", "manufacturing",
    "wholesale", "distributor", "stockist", "goods",
    "brand", "selling", "online shop"
]

service_keywords = [
    "consultancy", "consulting", "training", "repair",
    "installation", "cleaning", "insurance", "clinic",
    "veterinary", "maintenance", "recruitment",
    "professional services", "medical practice",
    "therapy", "lessons", "transport", "care services"
]


# Step 2: Create a separate DataFrame for company inspection

company_inspection = (
    df_selected[
        ["category", "company", "description"]
    ]
    .drop_duplicates(subset=["company"])
    .copy()
)


# Step 3: Prepare company descriptions for keyword matching

company_inspection["description_lower"] = (
    company_inspection["description"]
    .fillna("")
    .str.lower()
)


# Step 4: Count product and service keyword matches

company_inspection["product_score"] = (
    company_inspection["description_lower"]
    .apply(
        lambda description: sum(
            keyword in description for keyword in product_keywords
        )
    )
)

company_inspection["service_score"] = (
    company_inspection["description_lower"]
    .apply(
        lambda description: sum(
            keyword in description for keyword in service_keywords
        )
    )
)


# Step 5: Classify companies based on keyword matches

def classify_business(row):

    if row["product_score"] > 0 and row["service_score"] > 0:
        return "Mixed"

    elif row["product_score"] > 0:
        return "Product-based"

    elif row["service_score"] > 0:
        return "Service-based"

    else:
        return "Unclear"


company_inspection["business_type"] = (
    company_inspection.apply(classify_business, axis=1)
)


# Step 6: Review the initial classification results

print("Initial business classification:")
display(company_inspection["business_type"].value_counts())


# Step 7: Inspect companies classified as unclear

unclear_companies = company_inspection[
    company_inspection["business_type"] == "Unclear"
][["category", "company", "description"]].copy()

print("Companies classified as Unclear:", len(unclear_companies))
print("First 5 shown (descriptions shortened to 120 characters):")
display(unclear_companies.head(5).assign(description=lambda d: d["description"].str[:120]))


# ### 2.7 Keyword Refinement Based on Manual Company Inspection
# 
# Following the initial keyword-based classification, we will further inspect the company descriptions, particularly those classified as "Unclear" and "Mixed".
# 
# Based on our manual company selection criteria, we will identify additional words and phrases that indicate whether a business sells physical products or provides services.
# 
# The keyword lists will be expanded using relevant terms found during this manual inspection. The updated keywords will then be applied to the company descriptions to improve the preliminary classification.
# 
# This refinement will help identify businesses that may have been missed during the initial keyword search.
# 
# The updated classification will still be treated as preliminary, and companies requiring further clarification will be reviewed manually before making final selection decisions.

# In[6]:


# Step 1: Add additional product-related keywords

additional_product_keywords = [
    # Pet products
    "pet food", "dog food", "cat food", "pet supplies",
    "pet accessories", "dog bandanas", "pet id tags",
    "poo bags", "animal enclosures", "wire fencing",
    "flea treatments", "tick treatments", "worm treatments",

    # Home, garden and construction products
    "power tools", "hand tools", "tools and machinery",
    "garden tools", "garden furniture", "kitchen products",
    "building materials", "polycarbonate sheets",
    "aluminium profiles", "roofing accessories",
    "christmas trees", "plants",

    # Electronics
    "mobile phones", "smartphones", "tablets",
    "smartwatches", "consoles", "electronic devices",
    "refurbished devices", "emissions analysers",

    # Beauty and personal care products
    "cosmetics", "skincare", "haircare",
    "stick-on manicure", "gel products",
    "perfumes", "colognes", "fragrances",

    # Fashion and shopping products
    "period pads", "water bottles", "drinks bottles",
    "bags and backpacks", "clothing", "fashion",
    "name labels",

    # Hobbies, crafts and sports products
    "craft supplies", "craft storage units",
    "musical instruments", "trophies", "medals",
    "sports equipment"
]


# Step 2: Add additional service-related keywords

additional_service_keywords = [
    # Animal-related services
    "veterinary practice", "vet clinic", "animal hospital",
    "at-home euthanasia", "pet euthanasia",
    "pet cremation", "animal cremation",
    "pet transport", "animal rescue",
    "pet care services",

    # Beauty-related services
    "beauty treatments", "cosmetic treatments",
    "non surgical treatments", "beauty salon",

    # Construction and home-related services
    "homebuilder", "home builders", "building homes",
    "boiler grants", "boiler installation",
    "home installation",

    # Professional and other services
    "mobile network", "network provider",
    "surveyors", "surveying", "home surveys",
    "property valuations", "tool competitions",
    "psychic readings"
]


# Step 3: Combine original and additional keyword lists

updated_product_keywords = (
    product_keywords + additional_product_keywords
)

updated_service_keywords = (
    service_keywords + additional_service_keywords
)


# Step 4: Recalculate product and service keyword matches

company_inspection["product_score"] = (
    company_inspection["description_lower"]
    .apply(
        lambda description: sum(
            keyword in description
            for keyword in updated_product_keywords
        )
    )
)

company_inspection["service_score"] = (
    company_inspection["description_lower"]
    .apply(
        lambda description: sum(
            keyword in description
            for keyword in updated_service_keywords
        )
    )
)


# Step 5: Reclassify companies using the updated keywords

company_inspection["business_type"] = (
    company_inspection.apply(classify_business, axis=1)
)


# Step 6: Display updated classification results

print("Updated business classification:")
display(company_inspection["business_type"].value_counts())


# Step 7: Compare original and updated keyword counts

print("Original product keywords:", len(product_keywords))
print("Updated product keywords:", len(updated_product_keywords))

print("Original service keywords:", len(service_keywords))
print("Updated service keywords:", len(updated_service_keywords))


# Step 8: Inspect companies still classified as Unclear

unclear_companies = company_inspection[
    company_inspection["business_type"] == "Unclear"
][["category", "company", "description"]].copy()

print("Companies still classified as Unclear:", len(unclear_companies))
print("First 5 shown (descriptions shortened to 120 characters):")
display(unclear_companies.head(5).assign(description=lambda d: d["description"].str[:120]))


# Step 9: Inspect companies classified as Mixed

mixed_companies = company_inspection[
    company_inspection["business_type"] == "Mixed"
][["category", "company", "description"]].copy()

print("Companies classified as Mixed:", len(mixed_companies))
print("First 5 shown (descriptions shortened to 120 characters):")
display(mixed_companies.head(5).assign(description=lambda d: d["description"].str[:120]))


# Step 10: Review classification by category

print("Updated business type distribution by category:")

display(
    pd.crosstab(
        company_inspection["category"],
        company_inspection["business_type"]
    )
)


# ### 2.8 Selection of Product-Based Companies
# 
# The objective of this project is to analyse customer satisfaction with products by examining customer reviews and ratings.
# 
# The original dataset contains companies from different business types, including product retailers, manufacturers, service providers and businesses offering both products and services. Including all these businesses could affect the relevance of the analysis because customers may be reviewing different types of experiences.
# 
# For example, reviews of veterinary clinics, repair services or beauty salons may reflect service quality, staff behaviour or customer support rather than satisfaction with physical products.
# 
# To maintain consistency with the project objective, **only clearly identified product-based companies are retained**.
# 
# The following classification decisions are applied:
# 
# - **Product-based:** Retained for further analysis.
# - **Service-based:** Excluded because reviews primarily concern services.
# - **Mixed:** Excluded because reviews may reflect both product and service experiences.
# - **Unclear:** Excluded because the company's primary business activity cannot be confidently identified.
# 
# This selection approach helps reduce differences in the types of customer experiences represented in the dataset and keeps the analysis focused on product-related customer satisfaction.
# 
# Although this approach may exclude some relevant companies, it provides a more consistent dataset for investigating customer satisfaction with products. Some classification uncertainty may remain because the initial classification is based on company descriptions and keyword matching.

# In[7]:


# Step 1: Select companies classified as Product-based

selected_companies = company_inspection.loc[
    company_inspection["business_type"] == "Product-based",
    "company"
].unique()


# Step 2: Filter the original selected review data

df_product_reviews = df_selected[
    df_selected["company"].isin(selected_companies)
].copy()


# Step 3: Display final dataset information

print("Final dataset shape:", df_product_reviews.shape)

print("Number of selected companies:",
      df_product_reviews["company"].nunique())

print("Number of selected categories:",
      df_product_reviews["category"].nunique())


# Step 4: Display reviews by category

display(df_product_reviews["category"].value_counts())

# Step 5:Count unique companies in each category

companies_per_category = (
    df_product_reviews.groupby("category")["company"]
    .nunique()
    .sort_values(ascending=False)
)

print("Number of companies in each category:")
display(companies_per_category)


# Although this selection approach helps maintain a focus on product-related customer satisfaction, some relevant retailers may be excluded because of limitations in keyword-based company classification. Similarly, some businesses classified as product-based may also provide services. These limitations should be considered when interpreting the results.

# ### 2.9 Dataset Structure and Initial Quality Assessment
# 
# The final dataset contains customer reviews from companies classified as product-based.
# 
# Before proceeding with data cleaning, we examine its structure, dimensions, data types, missing values, duplicate records and the distribution of reviews across categories and companies.
# 
# This assessment helps us understand the quality and completeness of the selected dataset and identify any potential issues that may need attention during preprocessing.
# 
# At this stage, no records are removed or modified.

# In[8]:


# Check the final dataset structure

print("Dataset shape:", df_product_reviews.shape)

print("\nColumn names:")
print(df_product_reviews.columns.tolist())

print("\nData types:")
print(df_product_reviews.dtypes)

print("\nMissing values:")
display(df_product_reviews.isnull().sum())

print("\nExact duplicate rows:")
print(df_product_reviews.duplicated().sum())


# ### 2.10 Review Characteristics
# 
# Customer reviews vary in length. Some customers provide detailed descriptions of their experiences, while others leave only a few words.
# 
# Review length is an important characteristic in text analysis because it helps us understand how much information customers provide.
# 
# In this section, we calculate the length of each review using the number of characters. We then examine the distribution and identify unusually short or long reviews.
# 
# No reviews are removed or modified during this analysis.

# In[9]:


# Calculate the number of characters in each review

review_lengths = df_product_reviews["review"].fillna("").str.len()

# Display descriptive statistics

print("Review length statistics:")
display(review_lengths.describe())

# Count empty reviews

print("Number of empty reviews:")
print((review_lengths == 0).sum())


# ### 2.11 Shortest and Longest Reviews
# 
# We inspect the shortest and longest reviews to understand the variation in customer feedback.
# 
# Very short reviews may provide limited information about the customer's experience, while unusually long reviews may contain more detailed explanations.
# 
# This inspection helps identify potential text-processing challenges for later stages.

# In[10]:


# Display the three shortest reviews

print("Three shortest reviews:")

display(
    df_product_reviews.loc[
        review_lengths.nsmallest(3).index,
        ["title", "review", "stars"]
    ]
)

# Display the three longest reviews (review text shortened to 300 characters)

print("Three longest reviews (review text shortened to 300 characters):")

longest_reviews = df_product_reviews.loc[
    review_lengths.nlargest(3).index,
    ["title", "review", "stars"]
].copy()

longest_reviews["review"] = longest_reviews["review"].str[:300]

display(longest_reviews)


# ### 2.12 Distribution of Review Lengths
# 
# A histogram is used to visualise the distribution of review lengths.
# 
# It helps us understand whether most customer reviews are short, medium-length or long.
# 
# The distribution may be skewed if a small number of reviews are considerably longer than the majority.

# In[11]:


import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

plt.hist(review_lengths, bins=50)

plt.title("Distribution of Review Lengths")
plt.xlabel("Review Length (Characters)")
plt.ylabel("Number of Reviews")

plt.xlim(0, 2000)

plt.show()


# **Observation and Business Interpretation:**
# 
# The histogram shows that most customer reviews are relatively short, with the majority concentrated below 500 characters. The distribution is right-skewed, meaning that a smaller number of reviews are considerably longer than the majority.
# 
# The median review length is 267 characters, while the mean is approximately 322 characters. The maximum review length is 9,956 characters.
# 
# From a business perspective, customers provide feedback at different levels of detail. Short reviews may express a simple opinion, while longer reviews may describe specific product or delivery experiences.
# 
# This variation is important for text analysis because the amount of information available differs between reviews.
# 
# **Note:** The graph displays review lengths up to 2,000 characters for readability. Longer reviews are still included in the dataset.

# ### 2.13 Distribution of Star Ratings
# 
# **Objective:**
# 
# The purpose of this visualization is to understand how customer reviews
# are distributed across the five star-rating levels (1 to 5).
# 
# This helps identify whether customers tend to leave positive, neutral,
# or negative reviews and whether the dataset has an imbalance in
# rating distribution.
# 
# **Business Perspective:**
# 
# Understanding the distribution of customer ratings helps businesses
# identify the overall pattern of customer satisfaction.
# 
# A higher proportion of low ratings may indicate potential problems
# with product quality, delivery, or customer experience. A higher
# proportion of positive ratings may indicate generally favourable
# customer experiences.
# 
# **Validation:**
# 
# We will calculate the number and percentage of reviews for each
# star rating. These percentages will help confirm the patterns
# observed in the visualization.

# In[12]:


import matplotlib.pyplot as plt

# Calculate the number of reviews for each star rating
rating_counts = df_product_reviews["stars"].value_counts().sort_index()

# Calculate the percentage of reviews for each star rating
rating_percentages = (
    df_product_reviews["stars"].value_counts(normalize=True).sort_index() * 100
)

# Display the results
rating_summary = pd.DataFrame({
    "Number of Reviews": rating_counts,
    "Percentage (%)": rating_percentages.round(2)
})

display(rating_summary)

# Create a bar chart
plt.figure(figsize=(9, 5))

bars = plt.bar(
    rating_counts.index,
    rating_counts.values,
    edgecolor="black"
)

# Add review counts above each bar
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{int(height):,}",
        ha="center",
        va="bottom"
    )

plt.title("Distribution of Star Ratings", fontsize=14)
plt.xlabel("Star Rating")
plt.ylabel("Number of Reviews")
plt.xticks([1, 2, 3, 4, 5])
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()


# **Observation and Business Interpretation:**
# 
# The distribution shows that 5-star reviews represent the largest
# group, accounting for 25.11% of all reviews, followed by 4-star
# reviews at 21.45%. The smallest group consists of 2-star reviews
# at 16.50%.
# 
# When grouped together, positive reviews (4 and 5 stars) account
# for 46.56% of the dataset, while negative reviews (1 and 2 stars)
# represent 35.50%. Neutral reviews account for 17.93%.
# 
# From a business perspective, the dataset shows a higher share
# of positive customer feedback. However, the considerable proportion
# of negative reviews highlights opportunities to investigate
# customer dissatisfaction, particularly in areas such as product
# quality, delivery and customer service.
# 
# **Validation:**
# 
# The review counts and percentages were calculated directly from
# the dataset. These values confirm the distribution displayed
# in the bar chart.

# ### 2.14 Average Star Ratings by Product Category
# 
# **Objective:**
# 
# The purpose of this visualization is to compare the average customer
# star ratings across the nine selected product categories.
# 
# This helps identify which product categories receive relatively
# higher or lower customer ratings.
# 
# **Business Perspective:**
# 
# Comparing average ratings across categories can help businesses
# identify areas where customer satisfaction appears stronger or weaker.
# 
# Categories with lower average ratings may require further investigation
# into possible issues related to product quality, delivery or customer
# experience. Categories with higher average ratings may indicate
# more positive customer experiences.
# 
# **Validation:**
# 
# We will calculate the average star rating for each category and
# compare the results with the visualization. We will also display
# the number of reviews in each category to provide context for
# the average ratings.

# In[13]:


import matplotlib.pyplot as plt

# Calculate average star rating and number of reviews per category
category_rating_summary = (
    df_product_reviews.groupby("category")["stars"]
    .agg(["mean", "count"])
    .sort_values("mean", ascending=True)
)

# Display the results
category_rating_summary.columns = ["Average Rating", "Number of Reviews"]

display(category_rating_summary.round(2))

# Create a horizontal bar chart
plt.figure(figsize=(10, 6))

bars = plt.barh(
    category_rating_summary.index,
    category_rating_summary["Average Rating"],
    edgecolor="black"
)

# Add average ratings at the end of each bar
for bar in bars:
    width = bar.get_width()
    plt.text(
        width + 0.02,
        bar.get_y() + bar.get_height() / 2,
        f"{width:.2f}",
        va="center"
    )

plt.title("Average Star Rating by Product Category", fontsize=14)
plt.xlabel("Average Star Rating")
plt.ylabel("Product Category")
plt.xlim(0, 5)
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.show()


# **Observation and Business Interpretation:**
# 
# The graph shows that average customer ratings vary across the nine selected product categories.
# 
# Hobbies & Crafts has the highest average rating at 3.35, followed by Sports at 3.23 and Animals & Pets at 3.22. Construction & Manufacturing has the lowest average rating at 3.03, followed by Shopping & Fashion at 3.07.
# 
# However, the overall difference between the highest and lowest category averages is relatively small.
# 
# From a business perspective, these results suggest that customer satisfaction is broadly similar across the selected categories, although some categories receive slightly more favourable ratings than others.
# 
# The number of reviews in each category should also be considered when interpreting the averages.

# ### 2.15 Customer Complaint Analysis in Low-Rated Reviews
# 
# **Objective:**
# 
# The purpose of this analysis is to identify common problems mentioned in low-rated customer reviews (1 and 2 stars).
# 
# We will investigate four complaint areas:
# 
# - Refund and return problems
# - Product defects and quality issues
# - Poor customer service
# - Delivery problems
# 
# **Business Perspective:**
# 
# Identifying recurring complaints can help businesses understand the main sources of customer dissatisfaction.
# 
# For example, frequent mentions of damaged products may indicate quality-control problems, while complaints about delayed deliveries may highlight weaknesses in logistics.
# 
# **Validation:**
# 
# We will identify reviews containing specific complaint-related keywords and calculate the number and percentage of low-rated reviews mentioning each topic.
# 
# A review may mention more than one topic, so the percentages may not add up to 100%.
# 
# The keyword analysis provides an initial indication of complaint patterns. It does not identify every complaint or understand the full context of each review.

# In[14]:


import pandas as pd
import matplotlib.pyplot as plt
import re

# Select reviews with 1 or 2 stars
low_rated_reviews = df_product_reviews[
    df_product_reviews["stars"].isin([1, 2])
].copy()

# Combine title and review for topic analysis
review_text = (
    low_rated_reviews["title"].fillna("") + " " +
    low_rated_reviews["review"].fillna("")
).str.lower()

# Define complaint-related keywords
complaint_keywords = {
    "Refunds and Returns": [
        "refund", "refunded", "refunding",
        "return", "returned", "money back"
    ],

    "Product Defects": [
        "broken", "damaged", "faulty", "defective",
        "poor quality", "not working", "stopped working",
        "missing parts"
    ],

    "Customer Service": [
        "customer service", "no response", "no reply",
        "ignored", "unhelpful", "rude staff",
        "no support", "not answering"
    ],

    "Delivery Problems": [
        "deliver", "delivery", "delayed", "late",
        "parcel", "courier", "not arrived",
        "never arrived", "shipping"
    ]
}

# Count reviews mentioning each complaint topic
complaint_results = []
any_topic_matched = pd.Series(False, index=review_text.index)

for topic, keywords in complaint_keywords.items():

    pattern = r"\b(?:" + "|".join(
        re.escape(keyword) for keyword in keywords
    ) + r")\b"

    matches = review_text.str.contains(
        pattern, regex=True, na=False
    )

    any_topic_matched = any_topic_matched | matches

    complaint_results.append({
        "Complaint Topic": topic,
        "Number of Reviews": matches.sum(),
        "Percentage (%)": matches.mean() * 100
    })

# Add reviews where no complaint topic was matched
no_topic_matches = ~any_topic_matched

complaint_results.append({
    "Complaint Topic": "No Topic Matched",
    "Number of Reviews": no_topic_matches.sum(),
    "Percentage (%)": no_topic_matches.mean() * 100
})

# Create and display the summary
complaint_summary = pd.DataFrame(complaint_results)

complaint_summary["Percentage (%)"] = (
    complaint_summary["Percentage (%)"].round(2)
)

display(complaint_summary)

# Visualize complaint topics
plt.figure(figsize=(10, 5))

bars = plt.bar(
    complaint_summary["Complaint Topic"],
    complaint_summary["Percentage (%)"],
    edgecolor="black"
)

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.1f}%",
        ha="center",
        va="bottom"
    )

plt.title("Complaint Topics in Low-Rated Reviews")
plt.xlabel("Complaint Topics")
plt.ylabel("Percentage of Low-Rated Reviews (%)")
plt.xticks(rotation=20, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()


# **Observation and Business Interpretation:**
# 
# Delivery problems are the most frequently identified complaint topic, appearing in 35.60% of low-rated reviews. Refund and return issues account for 23.24%, followed by customer service complaints at 20.27% and product defects at 11.00%.
# 
# Additionally, 38.13% of low-rated reviews did not match any of the selected complaint topics.
# 
# From a business perspective, delivery-related issues appear to be an important area of customer dissatisfaction. Refund processes and customer service are also relevant areas for further investigation.
# 
# The results suggest that dissatisfaction is not limited to product defects; the overall purchasing and delivery experience also matters.
# 
# **Limitation:** These percentages are based on keyword matching. A review may mention multiple topics, and the absence of a keyword match does not mean that a review contains no complaint.

# ### 2.16 Positive Topics in High-Rated Reviews
# 
# **Objective:**
# 
# The purpose of this analysis is to identify common positive themes in customer reviews by examining reviews with 4 or 5 stars.
# 
# We focus on four areas: product quality, customer service, delivery experience and overall product satisfaction.
# 
# **Business Perspective:**
# 
# Understanding what customers appreciate can help businesses identify their strengths and maintain the aspects of their products and services that contribute to customer satisfaction.
# 
# For example, frequent positive mentions of product quality may indicate that customers are satisfied with the products they purchase.
# 
# **Validation:**
# 
# We identify reviews containing positive-topic keywords in their titles and review text. The number and percentage of reviews mentioning each topic are calculated. Reviews that do not match any of the selected topics are also reported. A review may mention more than one complaint topic, so the percentages of individual topics may add up to more than 100%.

# In[15]:


import pandas as pd
import matplotlib.pyplot as plt
import re

# Select reviews with 4 or 5 stars
high_rated_reviews = df_product_reviews[
    df_product_reviews["stars"].isin([4, 5])
].copy()

# Combine title and review for topic analysis
review_text = (
    high_rated_reviews["title"].fillna("") + " " +
    high_rated_reviews["review"].fillna("")
).str.lower()

# Define positive review keywords
positive_keywords = {
    "Product Quality": [
        "excellent quality", "good quality", "great quality",
        "high quality", "well made", "well-made",
        "good product", "excellent product", "great product"
    ],

    "Customer Service": [
        "customer service", "helpful staff", "friendly staff",
        "quick response", "prompt response", "very helpful",
        "excellent support", "great service"
    ],

    "Delivery Experience": [
        "fast delivery", "quick delivery", "prompt delivery",
        "delivered on time", "arrived on time",
        "early delivery", "fast shipping", "quick shipping"
    ],

    "Product Satisfaction": [
        "exactly as described", "as described",
        "as advertised", "very happy", "really happy",
        "highly recommend", "would recommend",
        "very satisfied", "great purchase"
    ]
}

# Count reviews mentioning each positive topic
positive_results = []
any_topic_matched = pd.Series(False, index=review_text.index)

for topic, keywords in positive_keywords.items():

    pattern = r"\b(?:" + "|".join(
        re.escape(keyword) for keyword in keywords
    ) + r")\b"

    matches = review_text.str.contains(
        pattern, regex=True, na=False
    )

    any_topic_matched = any_topic_matched | matches

    positive_results.append({
        "Positive Topic": topic,
        "Number of Reviews": matches.sum(),
        "Percentage (%)": matches.mean() * 100
    })

# Add reviews where no positive topic was matched
no_topic_matches = ~any_topic_matched

positive_results.append({
    "Positive Topic": "No Topic Matched",
    "Number of Reviews": no_topic_matches.sum(),
    "Percentage (%)": no_topic_matches.mean() * 100
})

# Create and display the summary
positive_summary = pd.DataFrame(positive_results)

positive_summary["Percentage (%)"] = (
    positive_summary["Percentage (%)"].round(2)
)

display(positive_summary)

# Visualize positive topics
plt.figure(figsize=(10, 5))

bars = plt.bar(
    positive_summary["Positive Topic"],
    positive_summary["Percentage (%)"],
    edgecolor="black"
)

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.1f}%",
        ha="center",
        va="bottom"
    )

plt.title("Positive Topics in High-Rated Reviews")
plt.xlabel("Positive Topics")
plt.ylabel("Percentage of High-Rated Reviews (%)")
plt.xticks(rotation=20, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()


# **Observation and Business Interpretation:**
# 
# Customer service is the most frequently identified positive topic, appearing in 16.78% of high-rated reviews. Product satisfaction accounts for 11.36%, followed by delivery experience at 10.81% and product quality at 10.23%.
# 
# A further 59.27% of high-rated reviews did not match any of the selected positive topics.
# 
# From a business perspective, positive mentions of customer service suggest that helpful and responsive support can contribute to favourable customer experiences. Product satisfaction and delivery experience are also relevant aspects of the purchasing journey.
# 
# However, many positive reviews do not contain the specific phrases included in the keyword lists. Therefore, the results represent selected positive themes rather than every reason customers give high ratings.
# 
# **Limitation:** The analysis uses keyword matching and does not fully understand the context or sentiment of each sentence.

# ### 2.17 Distinctive Words in Low-Rated and High-Rated Reviews
# 
# **Objective:**
# 
# The purpose of this analysis is to identify words that appear more frequently in low-rated reviews (1–2 stars) compared with high-rated reviews (4–5 stars).
# 
# This helps us explore differences in the language customers use when expressing satisfaction or dissatisfaction.
# 
# **Business Perspective:**
# 
# Words that occur more frequently in low-rated reviews may help identify language associated with customer dissatisfaction. Words that appear more frequently in high-rated reviews may indicate aspects of the customer experience that customers appreciate.
# 
# Understanding these differences can also help identify useful text features for the future star-rating prediction model.
# 
# **Validation:**
# 
# We will compare the percentage of reviews containing each word in both rating groups and identify the words with the largest differences.

# In[16]:


import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer

# Select low-rated and high-rated reviews
low_reviews = df_product_reviews[
    df_product_reviews["stars"].isin([1, 2])
]["review"].fillna("")

high_reviews = df_product_reviews[
    df_product_reviews["stars"].isin([4, 5])
]["review"].fillna("")

# Combine reviews
all_reviews = pd.concat([low_reviews, high_reviews])

# Convert text into word counts
vectorizer = CountVectorizer(
    stop_words="english",
    min_df=10
)

word_matrix = vectorizer.fit_transform(all_reviews)

# Create a DataFrame
word_df = pd.DataFrame(
    word_matrix.toarray(),
    columns=vectorizer.get_feature_names_out()
)

# Separate low-rated and high-rated reviews
low_word_df = word_df.iloc[:len(low_reviews)]
high_word_df = word_df.iloc[len(low_reviews):]

# Calculate word percentages
low_percentage = low_word_df.gt(0).mean() * 100
high_percentage = high_word_df.gt(0).mean() * 100

# Compare word percentages
word_comparison = pd.DataFrame({
    "Low-Rated (%)": low_percentage,
    "High-Rated (%)": high_percentage
})

# Calculate difference
word_comparison["Difference (%)"] = (
    word_comparison["High-Rated (%)"] -
    word_comparison["Low-Rated (%)"]
)

# Select 10 words from each group
low_words = word_comparison.nsmallest(10, "Difference (%)")
high_words = word_comparison.nlargest(10, "Difference (%)")

# Combine results
plot_data = pd.concat([low_words, high_words])

# Display results
display(plot_data.round(2))

# Plot the comparison
plt.figure(figsize=(10, 7))

plt.barh(
    plot_data.index,
    plot_data["Difference (%)"],
    edgecolor="black"
)

plt.axvline(0, color="black")

plt.title("Words Distinguishing Low-Rated and High-Rated Reviews")
plt.xlabel("Difference (%) - High-Rated minus Low-Rated")
plt.ylabel("Words")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.show()


# **Observation and Business Interpretation:**
# 
# The comparison highlights differences in the words used in low-rated and high-rated customer reviews.
# 
# Words such as "refund", "ordered", "told", "received", "email" and "disappointed" appear more frequently in low-rated reviews. These terms may reflect problems involving orders, refunds and communication.
# 
# In contrast, words such as "great", "good", "easy", "excellent", "quick" and "quality" appear more frequently in high-rated reviews. These terms reflect more favourable customer experiences.
# 
# The word "great" has the largest positive difference, appearing in 23.53% of high-rated reviews compared with 5.27% of low-rated reviews.
# 
# From a business perspective, the differences suggest that customer dissatisfaction is often expressed through problems with orders and communication, while positive experiences are associated with favourable descriptions of products and services.
# 
# These word patterns may also provide useful information for future text-based star-rating prediction.
# 
# **Limitation:** The comparison identifies word-frequency differences, not definitive sentiment or causes of customer satisfaction.

# ### 2.18 Average Star Ratings per Company
# 
# **Objective:**
# 
# The purpose of this analysis is to examine how average customer ratings vary across the selected companies.
# 
# We will calculate the average star rating and number of reviews for each company.
# 
# **Business Perspective:**
# 
# Comparing company ratings can help identify businesses that receive relatively higher or lower customer ratings.
# 
# This may help highlight differences in customer satisfaction across companies. However, companies with fewer reviews should be interpreted carefully because their average ratings may be less representative.
# 
# **Validation:**
# 
# We will compare the distribution of company average ratings and examine the variation between company averages and individual customer ratings within companies.

# In[17]:


import pandas as pd
import matplotlib.pyplot as plt

# Calculate average rating and number of reviews for each company
company_rating_summary = (
    df_product_reviews.groupby("company")["stars"]
    .agg(["mean", "count", "std"])
    .reset_index()
)

# Rename columns
company_rating_summary.columns = [
    "Company",
    "Average Rating",
    "Number of Reviews",
    "Rating Standard Deviation"
]

# Sort companies by average rating
company_rating_summary = company_rating_summary.sort_values(
    "Average Rating",
    ascending=False
)

# Filter companies with at least 30 reviews for ranking
reliable_companies = company_rating_summary[
    company_rating_summary["Number of Reviews"] >= 30
].copy()

# Display the 10 highest-rated companies
print("10 highest-rated companies (at least 30 reviews):")
display(reliable_companies.head(10).round(2))

# Display the 10 lowest-rated companies
print("10 lowest-rated companies (at least 30 reviews):")
display(
    reliable_companies.tail(10)
    .sort_values("Average Rating")
    .round(2)
)

# Calculate the overall average rating
overall_average = df_product_reviews["stars"].mean()

# Create a scatter plot using all companies
plt.figure(figsize=(10, 6))

plt.scatter(
    company_rating_summary["Number of Reviews"],
    company_rating_summary["Average Rating"],
    alpha=0.7,
    edgecolors="black"
)

plt.axhline(
    overall_average,
    linestyle="--",
    label=f"Overall Average: {overall_average:.2f}"
)

plt.title("Average Star Rating per Company")
plt.xlabel("Number of Reviews")
plt.ylabel("Average Star Rating")
plt.ylim(1, 5)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Calculate variation between company averages
between_company_std = company_rating_summary[
    "Average Rating"
].std()

# Calculate pooled variation within companies
company_variances = df_product_reviews.groupby("company")["stars"].agg(
    ["var", "count"]
).dropna()

pooled_within_variance = (
    (
        (company_variances["count"] - 1) *
        company_variances["var"]
    ).sum()
    /
    (company_variances["count"] - 1).sum()
)

within_company_std = pooled_within_variance ** 0.5

# Display variation measures
variation_summary = pd.DataFrame({
    "Measure": [
        "Variation between company averages",
        "Variation within companies"
    ],
    "Standard Deviation": [
        between_company_std,
        within_company_std
    ]
})

display(variation_summary.round(2))

print(
    "Companies excluded from top/bottom ranking due to fewer than 30 reviews:",
    len(company_rating_summary) - len(reliable_companies)
)


# **Observation and Business Interpretation:**
# 
# The scatter plot shows how average customer ratings vary across companies in relation to their number of reviews. Each point represents one company, and the horizontal reference line indicates the overall average rating.
# 
# The ten highest-rated companies with at least 30 reviews have average ratings ranging from 4.38 to 4.67. In comparison, the ten lowest-rated companies with at least 30 reviews have average ratings ranging from 2.72 to 2.93.
# 
# The standard deviation of company average ratings is 0.60, while the pooled standard deviation of individual ratings within companies is 1.41.
# 
# This indicates that individual customer ratings vary considerably within companies, even though average ratings differ between companies.
# 
# From a business perspective, the results suggest that customer satisfaction is not identical across businesses. However, company averages should be interpreted alongside the number of reviews and the variation in individual ratings.
# 
# **Limitation:** Companies with fewer than 30 reviews are excluded from the highest- and lowest-rated rankings because their average ratings may be less representative. The 30-review threshold is a practical reporting choice, not a statistical guarantee.

# # Step 3 – Preprocessing and Feature Engineering
# ### 3.1 Creating a Working Copy
# 
# A copy of the selected product reviews is created for preprocessing and feature engineering. The original dataset is preserved unchanged.

# In[18]:


# Create a working copy of the selected product reviews
df_clean = df_product_reviews.copy()

# Display the dataset dimensions
print("Dataset shape:", df_clean.shape)


# ### 3.2 Text Preprocessing
# 
# The title and review text are cleaned to prepare them for text analysis and machine learning. The text is converted to lowercase, HTML tags and URLs are removed, HTML entities are decoded, and unnecessary whitespace is normalized. The original title and review columns are preserved.

# In[19]:


import re
import html

# Function to clean text
def clean_text(text):

    # Handle missing values
    if pd.isna(text):
        return ""

    # Convert text to string
    text = str(text)

    # Decode HTML entities
    text = html.unescape(text)

    # Convert text to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # Normalize extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Apply text cleaning to title and review columns
df_clean["title_clean"] = df_clean["title"].apply(clean_text)
df_clean["review_clean"] = df_clean["review"].apply(clean_text)

# Display a few examples
df_clean[["title", "title_clean", "review", "review_clean"]].head(3)


# ### 3.3 Combining Title and Review
# 
# The cleaned title and review are combined into a single text column named `text`. This creates one complete text field for each customer review while retaining the original and cleaned columns separately.

# In[20]:


# Combine the cleaned title and review
df_clean["text"] = (
    df_clean["title_clean"] + " " + df_clean["review_clean"]
).str.strip()

# Display examples of the combined text
df_clean[["title_clean", "review_clean", "text"]].head(3)


# ### 3.4 Handling Empty Text
# 
# Reviews with no usable text after preprocessing are identified and excluded from the text-modelling dataset. The original preprocessed dataset is retained, while a separate dataset is created for text-based modelling.

# In[21]:


# Identify reviews with empty combined text
empty_text = df_clean["text"].str.strip().eq("")

# Count empty records
print("Number of empty text records:", empty_text.sum())

# Create a dataset containing only records with usable text
df_text = df_clean.loc[~empty_text].copy()

# Display the number of records before and after filtering
print("Records before filtering:", len(df_clean))
print("Records after filtering:", len(df_text))
print("Records excluded:", len(df_clean) - len(df_text))


# ### 3.5 Feature Engineering
# 
# Features are created to give the model information beyond the words themselves. Five numeric features are created in this section:
# 
# - **From the cleaned text (3.6):** `word_count`, `text_length` and `title_length`.
# - **From the raw review (3.7):** `exclamation_count` and `caps_ratio`. These use the raw `review` column because the cleaned text is lowercase and the capital letters are gone.
# 
# Section 3.8 then examines how the features relate to each other and to the star rating, and decides which of them are used as model inputs.

# ### 3.6 Text Length Features
# 
# Additional features are created from the cleaned review text to provide useful information for further analysis and machine learning. These features include word count, text length and title length.

# In[22]:


# Calculate the number of words in the combined text
df_text["word_count"] = df_text["text"].apply(
    lambda x: len(x.split())
)

# Calculate the number of characters in the combined text
df_text["text_length"] = df_text["text"].str.len()

# Calculate the number of characters in the cleaned title
df_text["title_length"] = df_text["title_clean"].str.len()

# Display the new features
df_text[[
    "text", "word_count", "text_length", "title_length"
]].head(3)


# In[23]:


# Remove intermediate cleaned text columns
df_text.drop(columns=["title_clean", "review_clean"], inplace=True)


# ### 3.7 Exclamation Marks and Capital Letters
# 
# **Question:** do exclamation marks and capital letters carry information about the rating?
# 
# - `exclamation_count`: number of `!` in the raw review
# - `caps_ratio`: share of capital letters in the raw review
# 
# **Evidence:** the average value of each numeric feature for each star rating.

# In[24]:


# Number of exclamation marks in the raw review
df_text["exclamation_count"] = df_text["review"].str.count("!")

# Share of capital letters in the raw review
df_text["caps_ratio"] = df_text["review"].apply(
    lambda text: sum(1 for ch in text if ch.isupper()) / max(len(text), 1)
)

# All numeric features created in this section
engineered_features = [
    "word_count", "text_length", "title_length",
    "exclamation_count", "caps_ratio"
]

# Evidence: average value of each feature for each star rating
display(df_text.groupby("stars")[engineered_features].mean().round(3))


# **Observation:**
# - Low-star reviews are longer: about 79 words at 1 star and about 49 words at 5 stars.
# - `exclamation_count` is U-shaped: high at 1 star (0.65) and at 5 stars (0.45), low in the middle (0.23 to 0.36 at 2 to 4 stars). A straight-line relationship cannot describe this well.
# - `caps_ratio` is almost flat (0.022 to 0.028).
# 
# **Business interpretation:** customers who are unhappy tend to write more to explain the problem. Length alone does not tell us whether a review is positive or negative.

# ### 3.8 Relationships Between the Features and the Star Rating
# 
# **Question:** are some features almost the same thing, and do they relate to the rating at all?
# 
# **Evidence:** the correlation between the features, and between each feature and the stars (Spearman).

# In[25]:


display(df_text[engineered_features].corr().round(2))

print("Correlation with stars (Spearman):")
display(
    df_text[engineered_features + ["stars"]]
    .corr(method="spearman")["stars"]
    .drop("stars")
    .round(2)
)


# **Observation:**
# - `word_count` and `text_length` have a correlation of 1.00 with each other. They contain the same information.
# - Spearman correlation with the stars: `word_count` -0.26, `text_length` -0.23, `title_length` -0.09, `exclamation_count` 0.01, `caps_ratio` 0.05.
# - All numeric features are weakly related to the rating. The words in the review must do most of the work.
# 
# **Decision for the model inputs:**
# - Keep `word_count`, `title_length` and `exclamation_count`.
# - Remove `text_length`, because it repeats `word_count`.
# - Remove `caps_ratio`, because it is almost unrelated to the rating and adds little.
# - `exclamation_count` is kept even though its Spearman value is close to 0, because Spearman cannot detect the U-shaped pattern seen in 3.7. We check in 4.9 whether the model uses it.
# 
# `text_length` and `caps_ratio` stay in the dataset for descriptive analysis.

# ### 3.9 Final Dataset Preparation
# 
# The preprocessed dataset is now complete. The final dimensions, column names and missing values are checked before the modelling stage.

# In[26]:


# Display the final dataset dimensions
print("Final dataset shape:", df_text.shape)

# Check for missing values
print("\nMissing values per column:")
display(df_text.isnull().sum())

# Display the final column names
print("\nFinal dataset columns:")
print(df_text.columns.tolist())


# # Step 4 – Modelling: Predicting the Star Rating
# 
# The brief describes star prediction as a **regression problem**: the model predicts a number between 1 and 5.
# 
# Every section follows the same flow: **Question, Evidence (the output), Decision and reason.**
# 
# ### 4.1 Model Input Preparation
# 
# **Decision:**
# 
# - **Target:** `stars`
# - **Inputs:** the review text (`text`) and three numeric features: `word_count`, `title_length` and `exclamation_count`.
# - **`text_length` is not an input.** It correlates 1.00 with `word_count` (section 3.8), so it carries the same information.
# - **`caps_ratio` is not an input.** It is almost unrelated to the rating (section 3.8) and adds little. Both columns stay in the dataset for descriptive analysis.
# - **`company`:** not an input. It is used only to split the data. If the model could see the company, it would learn "this company gets bad ratings" instead of learning from what customers write.
# - **`category`:** not an input. It describes the company, not the review, and the exploration (section 2.14) showed that the categories have similar average ratings. It is kept for the error analysis.
# - **`description`:** not an input. It was written by the company, not by the customer, and was only used to classify the companies in section 2.6.

# In[27]:


# Define the target variable
y = df_text["stars"]

# Define the input features
text_col = "text"
num_cols = ["word_count", "title_length", "exclamation_count"]
feature_cols = [text_col] + num_cols

X = df_text[feature_cols].copy()

# Display the input features and target
print("Input features:", X.columns.tolist())
print("Target variable:", y.name)

# Display their dimensions
print("Input features shape:", X.shape)
print("Target variable shape:", y.shape)

# Check for missing values
print("\nMissing values in input features:")
display(X.isnull().sum())
print("Missing values in target variable:", y.isnull().sum())


# ### 4.2 Company-Based Train/Test Split
# 
# **Question:** how do we split the data into training and test sets without fooling ourselves?
# 
# **Evidence from the exploration (section 2.18):** the company has a real effect on the rating. If the same company appears in both sets, the model can recognise the company style and the test score looks better than it really is.
# 
# **Decision:** split by **company**. 80% of the companies go into training, 20% into testing. The companies in the test set are **not present in the training set**, so the test shows how the model works on companies it has never seen.
# 
# - `random_state=42`: a fixed number, so the same split appears every time. The number itself does not matter, and it must not be changed after seeing results.
# - 80/20 is the usual convention.

# In[28]:


all_companies = pd.Series(df_text["company"].unique())
test_companies = all_companies.sample(frac=0.2, random_state=42)

test = df_text[df_text["company"].isin(test_companies)].copy()
train = df_text[~df_text["company"].isin(test_companies)].copy()

X_train, y_train = X.loc[train.index], y.loc[train.index]
X_test, y_test = X.loc[test.index], y.loc[test.index]

print("Train:", X_train.shape, "| Test:", X_test.shape)
print("Companies in train:", train["company"].nunique(), "| in test:", test["company"].nunique())
print("Companies in both sets:", len(set(train["company"]) & set(test["company"])))

# Evidence: are the star percentages similar in both sets?
compare = pd.DataFrame({
    "Train (%)": train["stars"].value_counts(normalize=True).sort_index() * 100,
    "Test (%)": test["stars"].value_counts(normalize=True).sort_index() * 100
}).round(1)
display(compare)


# **Observation:**
# - Train: 26,795 reviews from 348 companies. Test: 6,601 reviews from 87 companies.
# - 0 companies appear in both parts.
# - Star shares are close in train and test (for example 1 star: 18.9% vs 19.4%, 5 stars: 25.0% vs 25.5%).
# 
# **Reason:** reviews of the same company are similar. If a company were in both parts, the model could recognise it and the test score would look better than it is. Splitting by company tests the real case: a company the model has never seen.

# ### 4.3 Metrics
# 
# **Question:** how do we measure whether the predictions are good?
# 
# - **Average error (stars):** on average, how many stars the prediction is off. This is the main metric because it is easy to explain.
# - **RMSE:** like the average error, but big mistakes count more.
# - **R2:** how much of the differences in ratings the model explains. 0 means nothing, 1 means everything.
# - **Within 1 star (%):** share of predictions that are at most one star away.
# 
# Predictions are limited to the range 1 to 5, because no review can have fewer than 1 or more than 5 stars.

# In[29]:


import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def evaluate(y_true, y_pred):
    y_pred = np.clip(y_pred, 1, 5)
    return {
        "Average error (stars)": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
        "Within 1 star (%)": (np.abs(y_true - y_pred) <= 1).mean() * 100
    }


# ### 4.4 Baseline Model
# 
# **Question:** what score do we get without any model?
# 
# **Baseline:** predict the average star rating of the training data for every review. Any real model must do better than this, otherwise it learned nothing.

# In[30]:


baseline_value = y_train.mean()
print("Baseline prediction (same for every review):", round(baseline_value, 2))

baseline_pred = np.full(len(y_test), baseline_value)
baseline_results = evaluate(y_test.values, baseline_pred)

pd.DataFrame([baseline_results], index=["Baseline"]).round(3)


# ### 4.5 The Model: TF-IDF with Ridge Regression
# 
# **Why this model is a suitable choice (reasons, not a claim that it is the best):**
# 
# - Text becomes thousands of columns (one per word), and most are zero for any single review. Linear models handle this well and train in seconds.
# - **TF-IDF** gives more weight to words that are frequent in a review but rare overall, and less to words that appear everywhere.
# - **Ridge** is linear regression with a penalty on large weights. It stops the model from memorising the training reviews.
# - The weights show which words raise or lower the predicted rating, so the results can be explained to a retailer.
# - It predicts a number, which matches the regression task in the brief.
# 
# **Choices made:**
# 
# - Stop words such as "not", "no" and "never" are **kept**, because they change the meaning ("not good").
# - Word pairs (for example "not working") are tested.
# - Words that appear in fewer than 5 reviews are ignored (`min_df=5`).
# - The numeric features are scaled (`StandardScaler`) so that they are on the same scale as each other.
# - TF-IDF learns its vocabulary **only from the training data**.

# In[31]:


from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

preprocessor = ColumnTransformer([
    ("text", TfidfVectorizer(min_df=5, sublinear_tf=True), text_col),
    ("numbers", StandardScaler(), num_cols)
])

model = Pipeline([
    ("prep", preprocessor),
    ("ridge", Ridge())
])


# ### 4.6 Light Tuning with Cross-Validation
# 
# **Question:** which settings work best, without looking at the test set?
# 
# Two settings are tested:
# 
# - `ngram_range`: single words only (1,1), or single words and word pairs (1,2)
# - `alpha`: the strength of the Ridge penalty (a larger value means a simpler model)
# 
# The training set is split into 3 parts **by company** (`GroupKFold`). The model is trained on 2 parts and checked on the third, and this is repeated. The test set is not used here.

# In[32]:


from sklearn.model_selection import GridSearchCV, GroupKFold

param_grid = {
    "prep__text__ngram_range": [(1, 1), (1, 2)],
    "ridge__alpha": [1, 3, 10]
}

cv = GroupKFold(n_splits=3)

search = GridSearchCV(model, param_grid, cv=cv, scoring="neg_mean_absolute_error")
search.fit(X_train, y_train, groups=train["company"])

# Evidence: average error for each setting
cv_table = pd.DataFrame({
    "Word pairs": search.cv_results_["param_prep__text__ngram_range"],
    "Alpha": search.cv_results_["param_ridge__alpha"],
    "Average error (stars)": -search.cv_results_["mean_test_score"]
}).round(3)
display(cv_table)

print("Best settings:", search.best_params_)
best_model = search.best_estimator_


# **Observation (average error in stars, lower is better):**
# - Single words (1,1): alpha 1 = 0.707, alpha 3 = 0.704, alpha 10 = 0.735.
# - Words and word pairs (1,2): alpha 1 = 0.670, alpha 3 = 0.682, alpha 10 = 0.743.
# - Best setting: words and word pairs (1,2) with alpha 1. The gain over the best single-word setting is about 0.03 stars.
# 
# **Reason:** word pairs can capture phrases such as "will not", where one word alone can be misleading. The best alpha is at the edge of the small grid, so a smaller alpha could also be tested, but the gain is likely to be small.

# ### 4.7 Final Model Evaluation (run once)
# 
# The best model is now checked on the test set. This is done **once**, and nothing is changed afterwards because of the result.

# In[33]:


test_pred = best_model.predict(X_test)
model_results = evaluate(y_test.values, test_pred)

results_table = pd.DataFrame([baseline_results, model_results], index=["Baseline", "TF-IDF + Ridge"])
display(results_table.round(3))

improvement = (1 - model_results["Average error (stars)"] / baseline_results["Average error (stars)"]) * 100
print("Average error reduced by", round(improvement, 1), "% compared with the baseline")


# **Observation (test set, 6,601 reviews from 87 unseen companies):**
# - Baseline (always predicts 3.17): average error 1.284 stars, RMSE 1.463, R² 0.00, within 1 star 38.9%.
# - TF-IDF + Ridge: average error 0.632 stars, RMSE 0.822, R² 0.684, within 1 star 78.6%.
# - The average error is 50.8% lower than the baseline.
# 
# **Business interpretation:** the model is off by about 0.6 stars on average. The model can help prioritise reviews for further inspection by estimating their likely star ratings. However, predicted ratings should not replace the actual customer ratings.
# 
# **Why this model is a suitable choice:** Ridge is a simple linear model. It works well with thousands of word columns, it is fast, and every word gets a coefficient that can be read. That matters here because a retailer wants to know which words go with low ratings.

# ### 4.8 Error Analysis
# 
# **Question:** where does the model make mistakes?
# 
# First, a table with each test review, the true stars, the prediction and the error.

# In[34]:


results = test[["stars", "category", "text_length", "title", "review"]].copy()
results["predicted"] = np.clip(test_pred, 1, 5)
results["error"] = (results["predicted"] - results["stars"]).abs()

# Error by true star rating
by_star = results.groupby("stars").agg(
    reviews=("stars", "size"),
    mean_predicted=("predicted", "mean"),
    average_error=("error", "mean")
).round(2)
display(by_star)

# Spread of predictions for each true rating
data = [results.loc[results["stars"] == s, "predicted"] for s in [1, 2, 3, 4, 5]]
plt.figure(figsize=(8, 5))
plt.boxplot(data)
plt.title("Predicted rating for each true rating")
plt.xlabel("True star rating")
plt.ylabel("Predicted rating")
plt.grid(axis="y", alpha=0.3)
plt.show()


# **Observation:**
# - Average error: 1 star 0.87, 2 stars 0.56, 3 stars 0.54, 4 stars 0.59, 5 stars 0.59.
# - The mean prediction for 1-star reviews is 1.87 and for 5-star reviews 4.41. The model pulls its predictions towards the middle.
# - 1-star reviews are the weakest group, and they are the group a retailer is most interested in.
# 
# **Possible reason:** some 1-star reviews are not written in a negative way, or the stars do not match the text (see the worst predictions below).

# In[35]:


# Error by category
by_category = results.groupby("category")["error"].agg(["mean", "count"]).round(2)
by_category.columns = ["average_error", "reviews"]
display(by_category.sort_values("average_error"))

# Error by review length (4 equal groups)
results["length_group"] = pd.qcut(results["text_length"], 4,
                                  labels=["shortest 25%", "25-50%", "50-75%", "longest 25%"])
display(results.groupby("length_group", observed=True)["error"].mean().round(2))


# **Observation:**
# - By category: the average error ranges from 0.60 (Home & Garden) to 0.70 (Construction & Manufacturing). The spread is small.
# - By review length (shortest to longest quarter): 0.62, 0.61, 0.65, 0.65. Length makes little difference.
# 
# **Decision:** the differences are small, so no category needs its own model.

# In[36]:


# The 5 worst predictions
results["review_short"] = results["review"].str[:220]
worst = results.sort_values("error", ascending=False).head(5)
display(worst[["stars", "predicted", "title", "review_short"]].round(2))


# **Observation:**
# - All five worst predictions are 1-star reviews whose text is positive (for example praise for a website, a quick response or a product). The model predicts between 4.65 and 5.00.
# - The model reads the words, so it cannot know why the customer chose 1 star.
# 
# **Interpretation:** a possible explanation is that the star does not match the text, for example because the wrong star was chosen. This cannot be proven from the data. We keep these rows and mention the issue as a limitation, because it sets a ceiling on how well any text model can perform.

# ### 4.9 Model Interpretation: Word Coefficients
# 
# **Question:** which words are associated with a higher or lower predicted rating?
# 
# The model's weights (coefficients) show this. A positive weight is associated with a higher predicted rating, a negative weight with a lower one.
# 
# **Important:** the coefficients show **associations the model learned from the data, not causes**. A word with a negative weight does not prove that the word, or the problem it describes, makes customers give fewer stars.

# In[37]:


prep_fitted = best_model.named_steps["prep"]
feature_names = prep_fitted.get_feature_names_out()
coefficients = best_model.named_steps["ridge"].coef_

coef_table = pd.DataFrame({"feature": feature_names, "coefficient": coefficients})

word_table = coef_table[coef_table["feature"].str.startswith("text__")].copy()
word_table["feature"] = word_table["feature"].str.replace("text__", "", regex=False)

top_up = word_table.sort_values("coefficient", ascending=False).head(15)
top_down = word_table.sort_values("coefficient").head(15)

print("Words that raise the predicted rating:")
display(top_up.round(2))
print("Words that lower the predicted rating:")
display(top_down.round(2))

print("Numeric features:")
display(coef_table[coef_table["feature"].str.startswith("numbers__")].round(3))

# Chart
plot_data = pd.concat([top_down.sort_values("coefficient", ascending=False), top_up.sort_values("coefficient")])
plt.figure(figsize=(9, 8))
plt.barh(plot_data["feature"], plot_data["coefficient"], edgecolor="black")
plt.axvline(0, linewidth=1)
plt.title("Words with the strongest effect on the predicted rating")
plt.xlabel("Model weight")
plt.tight_layout()
plt.show()


# **Observation:**
# - Words associated with a higher predicted rating: great (+4.19), excellent (+3.49), good (+3.01), amazing, quickly, brilliant, love, easy, always, fantastic.
# - Words associated with a lower predicted rating: not (-4.39), poor (-3.56), terrible, awful, worst, useless, disappointing, disappointed, no, avoid. The phrase "will not" (-2.19) and the word "told" (-2.17) are also in the list.
# - The numeric features have very small coefficients: `word_count` -0.054, `title_length` -0.016, `exclamation_count` 0.003. In this linear model `exclamation_count` adds almost nothing. It is kept as agreed in section 3.8.
# 
# **Interpretation:** the coefficients are associations the model learned from the data, not causes. The positive words relate to speed and ease ("quickly", "easy", "always"). The negative words relate to quality and to feeling let down ("poor", "disappointed", "told").
# 
# **Check:** the words make sense for the rating. Strange words in this list would have been a warning sign.

# # Step 5 – Complaint Topic Modelling (NMF)
# 
# **Goal 2 of the project:** find the main complaint topics in 1 and 2 star reviews, without labelling them by hand.
# 
# **Method:** NMF (non-negative matrix factorisation). It finds groups of words that often appear together in the same reviews. Each group is a topic. We read the top words of each topic and name it ourselves, so **topic names are our interpretations of recurring word patterns**. Topic modelling does not prove the causes of dissatisfaction.
# 
# This method is unsupervised, so it does not use the stars to find topics. All 1 and 2 star reviews are used.
# 
# ### 5.1 Select the Reviews and Build the Word Table
# 
# **Choices:**
# 
# - Common English words such as "the" and "and" are removed. Negations are not needed for topics, because we look at what the complaint is about.
# - Words in fewer than 10 reviews are ignored (`min_df=10`).
# - Words in more than half of all reviews are ignored (`max_df=0.5`), because they do not separate topics.

# In[38]:


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

low = df_text[df_text["stars"] <= 2].copy()
print("Low-rated reviews:", len(low))

topic_vectorizer = TfidfVectorizer(stop_words="english", min_df=10, max_df=0.5)
topic_matrix = topic_vectorizer.fit_transform(low["text"])
topic_words = topic_vectorizer.get_feature_names_out()

print("Word table:", topic_matrix.shape)


# ### 5.2 Choose the Number of Topics
# 
# **Question:** how many topics make sense?
# 
# **Evidence:** the top 10 words of each topic, for 4 to 8 topics. There is no formula that gives the right answer. The number is chosen by **reading**: topics should be clearly different from each other, and each one should make sense.

# In[39]:


def show_topics(n_topics, n_words=10):
    nmf = NMF(n_components=n_topics, random_state=42, init="nndsvd", max_iter=400)
    nmf.fit(topic_matrix)
    for i, component in enumerate(nmf.components_):
        top = component.argsort()[::-1][:n_words]
        print("Topic", i + 1, ":", ", ".join(topic_words[top]))
    return nmf

for k in [4, 5, 6, 7, 8]:
    print("\n===== " + str(k) + " topics =====")
    _ = show_topics(k)


# **Observation (top words for 4 to 8 topics):**
# - 4 topics: customer service and product quality are mixed in one topic ("service, customer, product, poor, quality"). Wrong items, refunds and sizes are also mixed.
# - 5 topics: customer service gets its own topic (service, customer, response, reply).
# - 6 topics: a separate topic appears around "received, haven, parcel, ago", which looks like parcels that did not arrive.
# - 7 and 8 topics: the product topic splits into a very general topic ("disappointed, just, don, bought") and a product-condition topic ("quality, arrived, damaged"). Some words ("arrived", "delivered", "refund", "damaged") then appear in several topics, so the topics begin to overlap.
# 
# **Decision:** 6 topics. This is a judgement from reading the words, not the result of a score. A reader could also choose 5 or 7, so this is stated as a limitation.

# ### 5.3 Final Topics

# In[40]:


n_topics = 6

nmf = show_topics(n_topics)

# Each review gets the topic with the highest score
scores = nmf.transform(topic_matrix)
low["topic"] = scores.argmax(axis=1) + 1


# ### 5.4 Name the Topics
# 
# The names are our interpretation of the top words and of the example reviews in section 5.6. They are labels for recurring word patterns, not proven causes.

# In[41]:


topic_names = {1: "General product disappointment", 2: "Order delayed or cancelled", 3: "Late delivery", 4: "Wrong item, returns and refunds", 5: "Poor customer service", 6: "Parcel not received"}

low["topic_name"] = low["topic"].map(topic_names)


# ### 5.5 How Big Is Each Topic?
# 
# **Evidence:** share of low-rated reviews in each topic, and how the topics differ between categories and between 1 and 2 stars.

# In[42]:


# Share of each topic
share = (low["topic_name"].value_counts(normalize=True) * 100).round(1)
display(share)

plt.figure(figsize=(9, 5))
share.sort_values().plot(kind="barh", edgecolor="black")
plt.title("Share of complaint topics in 1 and 2 star reviews")
plt.xlabel("Percentage of low-rated reviews (%)")
plt.tight_layout()
plt.show()

# Topics by category (each row adds up to 100%)
print("Topics by category (%):")
display((pd.crosstab(low["category"], low["topic_name"], normalize="index") * 100).round(1))

# Topics by star rating
print("Topics by star rating (%):")
display((pd.crosstab(low["stars"], low["topic_name"], normalize="index") * 100).round(1))


# **Observation (share of the 11,857 reviews with 1 or 2 stars):**
# - General product disappointment: 36.0%
# - Late delivery: 16.4%
# - Poor customer service: 15.3%
# - Order delayed or cancelled: 13.0%
# - Wrong item, returns and refunds: 11.4%
# - Parcel not received: 7.9%
# 
# **Topic distribution conclusion:** Approximately 64% of low-rated reviews were assigned to topics related to delivery, order fulfilment, returns, refunds, missing parcels and customer service. The remaining 36% were assigned to a broader product-disappointment topic. These results indicate that supply-chain and service-related issues are prominent, although some topics overlap in meaning.
# 
# **1-star compared with 2-star reviews:** Poor customer service appears more frequently among 1-star reviews (18.7%) than among 2-star reviews (11.5%). This suggests that service-related problems are an important area to investigate when examining the most negative reviews. The general product-disappointment topic shows the opposite pattern (31.5% of 1-star and 41.2% of 2-star reviews).
# 
# **By category:** the late delivery topic has the highest share in Construction & Manufacturing (24.5%), Food, Beverages & Tobacco (21.0%) and Home & Garden (20.6%). General product disappointment has the highest share in Beauty & Well-being (40.5%) and Animals & Pets (40.0%). These are differences in how reviews were assigned to topics. The data cannot explain why they differ.

# ### 5.6 Check the Topics by Reading Reviews
# 
# **Question:** does each topic name match what customers write?
# 
# **Evidence:** 2 random reviews per topic. `random_state=1` makes the same reviews appear every time.

# In[43]:


for number, name in topic_names.items():
    print("=====", name, "=====")
    examples = low[low["topic"] == number].sample(2, random_state=1)
    for _, row in examples.iterrows():
        print("-", row["title"], "|", row["review"][:230].replace("\n", " "))
    print()


# **Observation (2 random examples per topic):**
# - Most examples fit their topic name: cancelled orders and out-of-stock items (order delayed or cancelled), slow delivery (late delivery), a missing item and items that did not arrive (parcel not received), and slow refunds with no replies (poor customer service).
# - The topics overlap. One "poor customer service" example is mainly about product quality. One "wrong item, returns and refunds" example is about a wrong carpet being fitted, which points to a service-type business that remained in the data. One "late delivery" example is about a wrongly addressed package.
# - "General product disappointment" is the loosest topic. Its examples mix a product that arrived late, a wrong size and a product described as good.
# 
# **Interpretation:** the topic names are reasonable labels for recurring word patterns, but each review is assigned to only one topic, so a review that mentions both a late delivery and no reply is counted once.

# ### 5.7 Business Recommendations

# The topics suggest areas that a retailer could investigate. They show what customers write about in low-rated reviews. They do not prove what caused the dissatisfaction, so each point below is a suggestion to check, not a confirmed fix.
# 
# - **General product disappointment (36.0%):** compare product photos, descriptions and size guides with the real item, and review feedback on product quality.
# - **Late delivery (16.4%):** check whether the delivery times shown to customers are realistic, especially in categories where this topic is larger (Construction & Manufacturing, Food, Beverages & Tobacco, Home & Garden).
# - **Poor customer service (15.3%):** look at how fast customers receive a reply, particularly for the most negative (1-star) reviews, where this topic is more frequent.
# - **Order delayed or cancelled (13.0%):** check whether stock levels on the website match the real stock, and whether customers are told early when an item is not available.
# - **Wrong item, returns and refunds (11.4%):** review picking and packing accuracy and the time needed to process refunds.
# - **Parcel not received (7.9%):** review tracking information, address checks and how missing-parcel claims are handled.

# # Step 6 – Summary and Limitations

# ### 6.1 Summary
# 
# - **Question:** can the star rating be predicted from the review text, and what do customers write about in low-rated reviews?
# - **Data:** 33,396 reviews from 435 product-based companies in nine categories.
# - **Model:** TF-IDF (words and word pairs) with Ridge regression. Inputs: the review text, `word_count`, `title_length` and `exclamation_count`.
# - **Fair test:** the data was split by company, cross-validation was also grouped by company, and the test set was used once. The 87 test companies were never seen during training.
# - **Result:** average error 0.632 stars (baseline 1.284), RMSE 0.822, R² 0.684, and 78.6% of predictions within 1 star. The average error is 50.8% lower than the baseline.
# - **Weak point:** 1-star reviews (average error 0.87). The worst predictions are 1-star reviews with positive text.
# - **Model use:** the model can help prioritise reviews for further inspection by estimating their likely star ratings. However, predicted ratings should not replace the actual customer ratings.
# - **Word coefficients:** they show associations learned by the model, not causes.
# - **Complaint topics:** approximately 64% of low-rated reviews were assigned to topics related to delivery, order fulfilment, returns, refunds, missing parcels and customer service. The remaining 36% were assigned to a broader product-disappointment topic. Some topics overlap in meaning, and the topic names are our interpretation of word patterns.

# ### 6.2 Limitations
# 
# - The reviews have no dates, so changes over time and delivery times cannot be studied.
# - There are at most about 100 reviews per company, and the companies were selected with a keyword method on their descriptions. Some service-type businesses may remain in the data.
# - Some star ratings do not match the review text (see the worst predictions). This limits how accurate any text model can be.
# - The model is weakest for 1-star reviews and pulls its predictions towards the middle.
# - Of the numeric features, only `word_count` has a noticeable coefficient. `exclamation_count` adds almost nothing in the linear model.
# - Only Trustpilot UK reviews written in English are included, and reviewers tend to be very happy or very unhappy. The results may not apply to other countries or review sites.
# - The number of topics (6) was chosen by reading the top words. Other numbers, such as 5 or 7, are also reasonable.
# - Each review is assigned to one topic only, and the topics overlap in meaning. Topic modelling does not prove the causes of dissatisfaction.
# - Word coefficients and topic shares describe patterns in the text. They do not show cause and effect.
