import json
import csv

def convert_json_to_csv(input_file, output_file):
    # Load the JSON data
    with open(input_file, 'r', encoding='utf-8') as file:
        products = json.load(file)

    # Remove duplicates while maintaining order
    unique_products = []
    seen = set()

    for product in products:
        # Clean the '&nbsp' from the price field
        if 'price' in product:
            product['price'] = product['price'].replace('&nbsp', ' ')

        # Fuse description with title
        title = product.get('title', '')
        description = product.get('description', '')
        
        # Combine them (e.g., "ZTE - ZTE NUBIA Neo2 5G")
        if description:
            product['title'] = f"{title} - {description}"
            
        # Remove the description key as it is now part of the title
        if 'description' in product:
            del product['description']

        # Convert the dictionary into a sorted tuple of items for hashing
        product_tuple = tuple(sorted(product.items()))
        
        if product_tuple not in seen:
            seen.add(product_tuple)
            unique_products.append(product)

    # Export to CSV
    if unique_products:
        # Set the column headers to match the remaining keys
        headers = ['title', 'price', 'image']
        
        with open(output_file, 'w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=headers)
            writer.writeheader()
            writer.writerows(unique_products)
            
        print(f"Success: {len(unique_products)} unique products have been saved to {output_file}.")
    else:
        print("No products found to convert.")

# Execute the function using your file name
convert_json_to_csv('scraping5.json', 'unique_products.csv')