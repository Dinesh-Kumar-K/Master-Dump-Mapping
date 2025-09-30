```markdown
This document outlines the process of mapping company names from an input file to a master dump of company data. The goal is to identify corresponding entries and enrich the input data with information from the master dump.

## 1. Importing Libraries and Setting Up Utilities

This section imports necessary Python libraries and defines utility functions for data manipulation and time stamping.

```python
import pandas as pd
import re
from difflib import SequenceMatcher
from tqdm import tqdm
import asyncio
tqdm.pandas()
import numpy as np
import time
from datetime import datetime, timedelta

def date_time():
    """Returns the current UTC time formatted as YYYY-MM-DD_HH-MM-SS, adjusted by IST (+5:30)."""
    return (datetime.utcnow() + timedelta(hours=5, minutes=30)).strftime('%Y-%m-%d_%H-%M-%S')
```

## 2. Mounting Google Drive (for Colab Environment)

If running in a Google Colab environment, this code mounts your Google Drive to access files.

```python
from google.colab import drive
drive.mount('/content/drive')
```

## 3. Defining Common Terms and Generalization Functions

This section defines a list of common company suffixes and related terms, along with functions to clean and generalize company names.

```python
common_terms = [
        'PRIVATE.', 'PVT.', 'PVT. LTD.', 'PVT. LTD',
        'CO.', 'CORPORATION', 'CORP', 'INC.', 'INC',
        'LLC', 'LLLP.', 'LIMITED LIABILITY', 'L.L.C.',
        'L.L.P.', 'L.P.', 'L.L.L.P.', 'L.L.L.P', 'LTD.', 'LIMITED.',
        'PRIVATE LIMITED.', 'PVT LTD.', 'PVT. LTD.', 'PVT. LTD',
        'INDIA.', 'PRIVATE', 'PVT', 'LTD', 'LIMITED', 'PRIVATE LIMITED', 'PVT LTD',
        'CO', 'LLP', 'LP', 'LLLP', '&', '\.', '\(\)', '(P)', 'Corporates', 'Corporate'
        'SOLUTIONS', 'SOLUTION', 'P.', 'P', '\.', 'india.', 'india', 'Liabili Ty', 'Servic Es',
        'Limi Ted', 'Private.Limited.', 'Limted', 'Lim Ited', 'Lmited', 'Limted', 'L Imited',
        'Liability', 'L iability', 'Li ability', 'Lia bility', 'Liab ility', 'Liabi lity', 'Liabil ity',
        'Liabilit y', 'L imited', 'Lim ited', 'Limit ed', 'Limite d', 'Services', 'Service','PARTNERSHIPS',
        'PARTNERSHIP', 'TECHNOLOGIES', 'GROUP', 'TECHNOLOGIE', 'TECHNOLOGY'
]

def generalize_company_name(name):
    """
    Generalizes a company name by converting to lowercase, removing bracketed content,
    trailing special characters, 'M/S', extra spaces, and common suffixes.
    Recursively calls itself to handle cases where removing a suffix reveals another suffix.
    """
    name = str(name).lower()
    pattern_bracket = r'\([^)]*\)'
    name = re.sub(pattern_bracket, ' ', name)
    end_char = r'[^\w\s]+$'
    name = re.sub(end_char, '', name)
    ms_pattern = r'^m/s[^\w\s]*\s*'
    name = re.sub(ms_pattern, '', name)
    name = re.sub(' +', ' ',name)
    name = name.strip()

    for term in common_terms:
        og_name = name
        name = re.sub(rf'(?i)\s{term}$','',name, flags=re.IGNORECASE).strip()
        if og_name != name:
            name = generalize_company_name(name) # Recursive call

    name = re.sub(' +', ' ',name)
    return name

def cmp_clean(cmp):
    """
    Cleans a company name by generalizing it, removing ' and ', and removing
    all non-alphanumeric characters, then a trailing 's' if present.
    """
    cmp = generalize_company_name(cmp)
    return re.sub(r's$', '', re.sub(r'[^a-zA-Z0-9]', '', cmp.replace(' and ','')))

def remove_special_characters(text):
    """
    Removes all non-alphanumeric characters except spaces from a string,
    converts to lowercase, and normalizes spaces.
    """
    cleaned_text = re.sub(r'[^A-Za-z0-9 ]', '', text.lower())
    space_clean = re.sub(r'\s+', ' ', cleaned_text)
    return space_clean
```

## 4. Testing `remove_special_characters` Function

This cell demonstrates the `remove_special_characters` function.

```python
remove_special_characters('apple (*          ) inb')
```

**Output:**
```
'apple inb'
```

## 5. Loading Data

This section loads the master company data and the input data from CSV files.

```python
# Load master dump data
dump_data = pd.read_csv('/content/drive/MyDrive/Company Projects/Master Dump Mapping/data/mastercompany_schema.csv')
dump_data = dump_data.dropna(subset=['company_name'])

# Load input data
input_df = pd.read_csv('/content/drive/MyDrive/Company Projects/Master Dump Mapping/data/missing input_file_from_mapped_output_file 27-01-2025.csv')
```

## 6. Initial Data Inspection

Displaying the head of the input DataFrame to understand its structure.

```python
input_df.head(10)
```

## 7. Data Cleaning and Preprocessing

This section applies the cleaning functions to create new, standardized columns in both the input and dump DataFrames.

```python
# Clean names in input_df
input_df['clean_name'] = input_df['Company Name.1'].progress_apply(lambda x: generalize_company_name(x))
input_df['normal_clean_name'] = input_df['Company Name.1'].progress_apply(lambda x: remove_special_characters(x))

# Clean names in dump_data
dump_data['normal_clean_name'] = dump_data['company_name'].progress_apply(lambda x: remove_special_characters(x))

# Apply a specific cleaning for the dump data (commented out in the original notebook)
# dump_data['clean_name'] = dump_data['company_name'].progress_apply(lambda x: generalize_company_name(x))

# Further cleaning by removing special characters from generalized names
dump_data['sp_clean_name'] = dump_data['clean_name'].progress_apply(lambda x: remove_special_characters(x))
input_df['sp_clean_name'] = input_df['clean_name'].progress_apply(lambda x: remove_special_characters(x))

# Add refer_id columns for merging later
dump_data['refer_id'] = dump_data.index
input_df['refer_id'] = input_df.index

# Filter input_df to keep names longer than 2 characters
input_df['len_name'] = input_df['clean_name'].apply(lambda x: len(x))
input_df = input_df[input_df['len_name'] > 2].reset_index(drop=True)
```

## 8. Inspecting Input DataFrame Shape

Showing the dimensions of the input DataFrame after filtering.

```python
input_df.shape
```

## 9. Splitting Master Dump Data

The master dump data is split into four parts to facilitate parallel processing or chunked matching.

```python
split_parts = np.array_split(dump_data[['normal_clean_name', 'refer_id']], 4)

test_dump_data_part1df = split_parts[0]
test_dump_data_part2df = split_parts[1]
test_dump_data_part3df = split_parts[2]
test_dump_data_part4df = split_parts[3]
```

## 10. Creating a Copy of Input Data for Testing

A copy of the filtered input DataFrame is made for potential testing or specific operations.

```python
test_input_df = input_df.copy()[0:]
```

## 11. Inspecting Test Input DataFrame

Displaying the head of the test input DataFrame.

```python
test_input_df
```

## 12. Asynchronous Matching Functions

This section defines asynchronous functions for matching company names. It uses `asyncio` and `re.search` to find matches.

```python
async def relevant_match_part(text, id, part_df):
    """
    Performs a search for a given company name (text) within a specific part of the dump data.
    Filters the DataFrame to find rows where 'normal_clean_name' contains the text.
    Returns the input ID and the matching 'refer_id' values from the dump data.
    """
    filtered_df = part_df[part_df['normal_clean_name'].str.contains(text, case=False, na=False)]
    return id, filtered_df['refer_id'].values

# Dictionary mapping part numbers to DataFrames
part_dfs = [
test_dump_data_part1df,
test_dump_data_part2df,
test_dump_data_part3df,
test_dump_data_part4df,
]

async def relevant_match_part1(text, id, part_df):
    """
    An alternative matching function that appears to use the global 'dump_data' DataFrame
    and the 'sp_clean_name' column for matching, potentially overriding the 'part_df' argument.
    """
    print(text) # This print statement might be for debugging.
    # filtered_df = part_df[part_df['normal_clean_name'].str.contains(text, na=False)]
    filtered_df = dump_data[dump_data['sp_clean_name'].str.contains(text.strip(), na=False, case=False)]
    return id,filtered_df['refer_id'].values

async def mapping1(text, id):
    """
    Executes matching using the first two parts of the split dump data.
    """
    # tasks = [relevant_match_part1(text, id, part_df) for part_df in part_dfs]
    results = [await relevant_match_part1(text, id, part_df) for part_df in part_dfs[:2]]
    # results = await asyncio.gather(*tasks)
    return results

async def mapping2(text, id):
    """
    Executes matching using the last two parts of the split dump data.
    """
    # tasks = [relevant_match_part1(text, id, part_df) for part_df in part_dfs]
    results = [await relevant_match_part1(text, id, part_df) for part_df in part_dfs[2:]]
    # results = await asyncio.gather(*tasks)
    return results

async def main_mapping_compile(text, id, semaphore):
    """
    The main asynchronous function to orchestrate the matching process for a given input company.
    It uses a semaphore to limit concurrent operations and updates a progress bar.
    """
    async with semaphore:
        global main_bar
        # tasks = [mapping1(text, id), mapping2(text, id)]
        tasks = [relevant_match_part1(text, id, None)] # This seems to always use the full dump_data
        results = await asyncio.gather(*tasks)
        main_bar.update(1)
        return results

async def main_compile(df):
    """
    Compiles the asynchronous mapping for a DataFrame (batch of input companies).
    Sets up a semaphore and creates tasks for each company in the DataFrame.
    """
    semaphore = asyncio.Semaphore(20)
    results = [await main_mapping_compile(text, id, semaphore) for id, text in zip(df['refer_id'], df['sp_clean_name'])]
    # tasks = [mapping(text, id, semaphore) for id, text in zip(df['refer_id'], df['sp_clean_name'])]
    # results = await asyncio.gather(*tasks)
    return results
```

## 13. Batching Input Data

The input DataFrame is split into batches for more manageable processing, especially when dealing with large datasets.

```python
batch_size = 500
batch_df = [test_input_df[i:i+batch_size] for i in range(0, len(test_input_df), batch_size)]
```

## 14. Using ThreadPoolExecutor for Parallel Processing

This section sets up a `ThreadPoolExecutor` to run the asynchronous `main_compile` function in parallel across the batches.

```python
from concurrent.futures import ThreadPoolExecutor

global main_bar
main_bar = tqdm(total=len(test_input_df), desc='Mapping inProgress')
main_bar.clear()

results = []
with tqdm(total=len(batch_df), desc='Batch Progress') as batch_bar:
  with ThreadPoolExecutor(max_workers=10) as executor:
      for i in executor.map(main_compile, batch_df[:1]): # Processing only the first batch [:1]
          results.extend(await i)
```

## 15. Flattening Results

The nested list of results from the asynchronous operations is flattened into a single list.

```python
def flatten(nested_list):
    """
    Recursively flattens a nested list into a single list.
    """
    flat_list = []
    for item in nested_list:
        if isinstance(item, list):
            flat_list.extend(flatten(item))  # Recursively flatten the list
        else:
            flat_list.append(item)  # Add the item to the flat list
    return flat_list

fresults = flatten(results)
```

## 16. Creating Output DataFrame

The flattened results are converted into a DataFrame and processed to create a clear mapping table.

```python
output_df = pd.DataFrame(fresults)
output_vdf = output_df.explode(1).dropna().reset_index(drop=True)
output_vdf.columns = ['refer_id', 'match_id_0']
```

## 17. Displaying Output DataFrame

Showing the structure of the created mapping DataFrame.

```python
output_vdf
```

## 18. Saving Intermediate Results (Commented Out)

This commented-out section shows how intermediate mapping results could be saved to a CSV file.

```python
# start_idx = test_input_df.index[0]
# stop_idx = test_input_df.index[-1]
# output_vdf.to_csv(f'/content/drive/MyDrive/Company Projects/Master Dump Mapping/data/{str(start_idx)}-{str(stop_idx)} out of 48k master_dump_mapping_output_file_{date_time()}.csv')
```

## 19. Merging Input Data with Match IDs

The input DataFrame is merged with the `output_vdf` to add the identified `match_id_0` to each input record.

```python
map_inpu_df = pd.merge(test_input_df, output_vdf, left_on='refer_id', right_on='refer_id', how='left')
```

## 20. Merging with Master Dump Data

The data is further merged with the master dump data using the `match_id_0` to retrieve corresponding information from the master dump. Suffixes are used to disambiguate column names.

```python
map_dump_df = pd.merge(
    map_inpu_df,
    dump_data,
    left_on='match_id_0',
    right_on='refer_id',
    how='left',
    suffixes=('_input', '_dump')  # Add suffixes to clearly distinguish columns from each DataFrame
)
```

## 21. Selecting and Renaming Columns

Specific columns are selected and potentially renamed to create a structured output DataFrame.

```python
map_dump_df = map_dump_df[['Company Name', 'Company Name.1',
       'Ready For Application', 'Cleaned Company Url', 'clean_name_x',
       'normal_clean_name_x', 'refer_id_x', 'len_name', 'sp_clean_name_x',
       'normal_clean_name_input', 'clean_name_input', 'sp_clean_name_input',
       'refer_id_input', 'match_id_0',
       'about', 'company_name', 'company_tags', 'ready_for_application',
       'client_tag', 'vertical_sub_segment', 'draup_verticals',
       'vertical_segment', 'is_product_service_contender',
       'product_visibility', 'subsidiary_verticals', 'rfa_modified_on',
       'summarized_desc', 'hq_location', 'company_url', 'cleaned_company_url',
       'normal_clean_name_dump', 'clean_name_dump', 'refer_id_dump',
       'sp_clean_name_dump']]
```

## 22. Saving Merged Data (Commented Out)

A commented-out section shows how the merged data could be saved to an Excel file.

```python
# map_dump_df.to_excel('/content/drive/MyDrive/Company Projects/Master Dump Mapping/data/Sample Output Map with Master Dump File 21-01-2025.xlsx')
```

## 23. Displaying Original Input Data

Showing the original input DataFrame for reference.

```python
input_df
```

## 24. Loading Pre-mapped Data

This section loads a previously saved CSV file containing mapped data.

```python
mapped_df = pd.read_csv('/content/drive/MyDrive/Company Projects/Master Dump Mapping/data/Final_Data_Mapping_with_Master_Dump_Output_21_01_2025.csv')
```

## 25. Selecting Columns from Pre-mapped Data

Specific columns are selected from the loaded `mapped_df`.

```python
mapped_df = mapped_df[['Company Name', 'Company Name.1',
       'Ready For Application', 'Cleaned Company Url', 'clean_name_x',
       'normal_clean_name_x', 'refer_id_x', 'len_name', 'sp_clean_name_x',
       'match_id', 'about', 'company_name', 'company_tags',
       'ready_for_application', 'client_tag', 'vertical_sub_segment',
       'draup_verticals', 'vertical_segment', 'is_product_service_contender',
       'product_visibility', 'subsidiary_verticals', 'rfa_modified_on',
       'summarized_desc', 'hq_location', 'company_url', 'cleaned_company_url',
       'normal_clean_name_y', 'clean_name_y', 'refer_id_y', 'sp_clean_name_y']]
```

## 26. Concatenating Mapped DataFrames

The newly processed `map_dump_df` is concatenated with the previously loaded `mapped_df` to create a combined dataset.

```python
final_mapped_mdf = pd.concat([mapped_df, map_dump_df], axis=0).reset_index(drop=True)
```

## 27. Further Cleaning and Similarity Scoring

This section performs additional cleaning on company names (`company_name_x` and `company_name_y`) and calculates a similarity score between them using `SequenceMatcher`.

```python
final_mapped_mdf['company_name_x'] = final_mapped_mdf['Company Name'].progress_apply(lambda x: str(x).lower().split(' private')[0])
final_mapped_mdf['company_name_y'] = final_mapped_mdf['company_name'].progress_apply(lambda x: str(x).lower().split(' private')[0])

final_mapped_mdf['company_name_x'] = final_mapped_mdf['company_name_x'].progress_apply(cmp_clean)
final_mapped_mdf['company_name_y'] = final_mapped_mdf['company_name_y'].progress_apply(cmp_clean)

final_mapped_mdf['simliraity_score'] = final_mapped_mdf.progress_apply(lambda x: SequenceMatcher(None, x['company_name_x'], x['company_name_y']).ratio(), axis=1)
```

## 28. Filtering for a Specific Company Name

This demonstrates how to filter the `final_mapped_mdf` to find records related to 'eagleburgmann'.

```python
final_mapped_mdf[final_mapped_mdf['normal_clean_name_y'].str.contains('eagleburgmann', na=False)]
```

## 29. Displaying Column Names

Showing all column names in the `final_mapped_mdf` DataFrame.

```python
final_mapped_mdf.columns
```

## 30. Searching for Specific Terms in Dump Data

This cell demonstrates searching within the `dump_data` for company names containing "processing machines".

```python
dump_data[dump_data['normal_clean_name'].str.contains('processing machines', na=False, case=False)]
```

## 31. Final Output Saving

The final, processed DataFrame `final_mapped_mdf` is saved to a CSV file.

```python
final_mapped_mdf.to_csv('/content/drive/MyDrive/Company Projects/Master Dump Mapping/data/Final_Data_Mapping_with_Master_Dump_Output_27_01_2025.csv')
```
```