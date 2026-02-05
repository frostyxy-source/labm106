
import os
import json
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator, ValidationError
from openai import OpenAI
from dotenv import load_dotenv
from datetime import datetime

# --- CONFIGURATION ---
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

print("="*70)
print("  API JSON VALIDATION WITH PYDANTIC - LAB M1.06")
print("="*70)

# --- STEP 2: PYDANTIC DATA MODELS ---

class ProductRequest(BaseModel):
    """
    Input validation model for product listing requests.
    
    Validates that incoming JSON contains all required fields
    with correct types and business logic constraints.
    """
    product_name: str = Field(
        ..., 
        min_length=2, 
        max_length=100,
        description="Product name between 2-100 characters"
    )
    price: float = Field(
        ..., 
        gt=0,
        description="Product price must be positive"
    )
    category: str = Field(
        ...,
        description="Product category (e.g., Electronics, Furniture)"
    )
    additional_info: Optional[str] = Field(
        None,
        description="Optional additional product information"
    )
    image_source: str = Field(
        ...,
        description="Path or URL to product image"
    )

    @field_validator('price')
    @classmethod
    def price_must_be_realistic(cls, v):
        """Custom validator: Ensure price is within reasonable business range"""
        if v > 10000:
            raise ValueError('Price seems unusually high (>$10,000). Please verify.')
        return v
    
    @field_validator('product_name')
    @classmethod
    def name_must_not_be_empty(cls, v):
        """Custom validator: Ensure product name is not just whitespace"""
        if not v.strip():
            raise ValueError('Product name cannot be empty or whitespace only')
        return v.strip()
    
    @field_validator('category')
    @classmethod
    def category_must_be_valid(cls, v):
        """Custom validator: Ensure category is from allowed list"""
        allowed_categories = [
            'Electronics', 'Furniture', 'Clothing', 'Books', 
            'Home & Garden', 'Sports', 'Toys', 'Food & Beverage'
        ]
        if v not in allowed_categories:
            raise ValueError(f'Category must be one of: {", ".join(allowed_categories)}')
        return v


class ProductListing(BaseModel):
    """
    Output validation model for ChatGPT-generated listings.
    
    Ensures that ChatGPT's response matches our required format
    with proper structure and content length.
    """
    title: str = Field(
        ..., 
        max_length=60,
        description="SEO-optimized title (max 60 chars)"
    )
    description: str = Field(
        ..., 
        min_length=150,
        description="Detailed product description (min 150 chars)"
    )
    features: List[str] = Field(
        ..., 
        min_length=5, 
        max_length=7,
        description="List of 5-7 key product features"
    )
    keywords: str = Field(
        ...,
        description="SEO keywords for the product"
    )
    
    @field_validator('features')
    @classmethod
    def features_must_have_content(cls, v):
        """Ensure all features are non-empty"""
        for feature in v:
            if not feature.strip():
                raise ValueError('Features cannot be empty strings')
        return v


# --- STEP 3: JSON VALIDATION FUNCTIONS ---

def load_and_validate_json(filepath: str) -> Optional[ProductRequest]:
    """
    Load JSON file and validate using Pydantic model.
    
    Args:
        filepath: Path to JSON file
        
    Returns:
        ProductRequest object if valid, None if invalid
    """
    try:
        # Check file exists
        if not os.path.exists(filepath):
            print(f"   ✗ ERROR: File not found: {filepath}")
            return None
        
        # Load JSON
        with open(filepath, 'r') as f:
            raw_data = json.load(f)
        
        # Validate with Pydantic
        validated_data = ProductRequest(**raw_data)
        print(f"   ✓ Input validation PASSED")
        return validated_data
        
    except json.JSONDecodeError as e:
        print(f"   ✗ JSON DECODE ERROR: Invalid JSON format")
        print(f"      {str(e)}")
        return None
        
    except ValidationError as e:
        print(f"   ✗ VALIDATION ERROR: Input data invalid")
        print("      Errors found:")
        for error in e.errors():
            field = " → ".join(str(loc) for loc in error['loc'])
            print(f"         • {field}: {error['msg']}")
        return None
        
    except Exception as e:
        print(f"   ✗ UNEXPECTED ERROR: {str(e)}")
        return None


# --- STEP 4: CHATGPT API INTEGRATION ---

def generate_listing_with_chatgpt(product_data: ProductRequest) -> Optional[dict]:
    """
    Generate product listing using ChatGPT API with validated input.
    
    Args:
        product_data: Validated ProductRequest object
        
    Returns:
        Dictionary with validated listing data, or None if generation fails
    """
    # Build prompt
    prompt = f"""You are an expert e-commerce copywriter. Create a compelling product listing.

Product Details:
- Name: {product_data.product_name}
- Price: ${product_data.price:.2f}
- Category: {product_data.category}
- Additional Info: {product_data.additional_info or 'None provided'}

Requirements:
1. Title: SEO-optimized, max 60 characters
2. Description: Compelling, 150-200 words
3. Features: List exactly 5-7 key product features
4. Keywords: 10-15 relevant SEO keywords

Format your response as valid JSON with this exact structure:
{{
  "title": "Your SEO title here",
  "description": "Your detailed description here",
  "features": ["feature 1", "feature 2", "feature 3", "feature 4", "feature 5"],
  "keywords": "keyword1, keyword2, keyword3"
}}"""

    try:
        # Call OpenAI API
        print(f"   → Calling ChatGPT API...")
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"}  # Ensures JSON output
        )
        
        # Parse response
        raw_output = json.loads(response.choices[0].message.content)
        print(f"   ✓ ChatGPT response received")
        
        # Validate output with Pydantic
        validated_output = ProductListing(**raw_output)
        print(f"   ✓ Output validation PASSED")
        
        return validated_output.model_dump()
        
    except ValidationError as e:
        print(f"   ✗ OUTPUT VALIDATION ERROR: ChatGPT response invalid")
        print("      Errors found:")
        for error in e.errors():
            field = " → ".join(str(loc) for loc in error['loc'])
            print(f"         • {field}: {error['msg']}")
        return None
        
    except Exception as e:
        print(f"   ✗ API ERROR: {str(e)}")
        return None


# --- STEP 5 & 6: CLIENT REQUEST HANDLER ---

def process_product_request(json_filepath: str) -> Optional[dict]:
    """
    Complete workflow: Load → Validate Input → API Call → Validate Output
    
    Args:
        json_filepath: Path to JSON request file
        
    Returns:
        Dictionary with validated listing or None if any step fails
    """
    print(f"\n{'='*70}")
    print(f"  PROCESSING: {json_filepath}")
    print(f"{'='*70}")
    
    # Step 1: Load and validate input
    print("\n[STEP 1] Loading and validating input JSON...")
    validated_input = load_and_validate_json(json_filepath)
    
    if validated_input is None:
        print("\n❌ FAILED: Input validation failed. Stopping process.")
        return None
    
    # Step 2: Generate listing with ChatGPT
    print("\n[STEP 2] Generating listing with ChatGPT...")
    listing_result = generate_listing_with_chatgpt(validated_input)
    
    if listing_result is None:
        print("\n❌ FAILED: Listing generation or output validation failed.")
        return None
    
    # Success!
    print("\n" + "="*70)
    print("✅ SUCCESS: Complete workflow executed successfully!")
    print("="*70)
    
    return listing_result


def run_test_suite():
    """
    Test runner for all example JSON files.
    Demonstrates validation with valid and invalid inputs.
    """
    print("\n" + "="*70)
    print("  RUNNING COMPREHENSIVE TEST SUITE")
    print("="*70)
    
    test_files = [
        "test_valid_1.json",
        "test_valid_2.json",
        "test_invalid_negative_price.json",
        "test_invalid_missing_field.json",
        "test_invalid_wrong_category.json"
    ]
    
    results = {
        "passed": 0,
        "failed": 0,
        "total": len(test_files)
    }
    
    for test_file in test_files:
        result = process_product_request(test_file)
        
        if result:
            results["passed"] += 1
            print(f"\n📊 GENERATED LISTING PREVIEW:")
            print(f"   Title: {result['title']}")
            print(f"   Description: {result['description'][:100]}...")
            print(f"   Features: {len(result['features'])} items")
            print(f"   Keywords: {result['keywords'][:50]}...")
        else:
            results["failed"] += 1
        
        print("\n" + "-"*70)
    
    # Final summary
    print("\n" + "="*70)
    print("  TEST SUITE SUMMARY")
    print("="*70)
    print(f"  Total Tests:  {results['total']}")
    print(f"  ✓ Passed:     {results['passed']}")
    print(f"  ✗ Failed:     {results['failed']}")
    print(f"  Success Rate: {(results['passed']/results['total']*100):.1f}%")
    print("="*70)


# --- MAIN EXECUTION ---
if __name__ == "__main__":
    print("\n🚀 Starting API JSON Validation Demo...\n")
    
    # Run the comprehensive test suite
    run_test_suite()
    
    print("\n✅ Demo completed! Check output above for validation results.\n")
