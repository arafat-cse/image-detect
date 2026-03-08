import requests
import os
import time
import argparse
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

def create_session():
    session = requests.Session()
    retry = Retry(
        total=5,
        backoff_factor=1, 
        status_forcelist=[500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session

def download_images(query, api_key, search_engine_id, num_images=200):
    if not os.path.exists(query):
        os.makedirs(query)
    
    base_url = "https://www.googleapis.com/customsearch/v1"
    session = create_session()
    
    images_downloaded = 0
    start_index = 1
    backoff_time = 5  
    
    while images_downloaded < num_images:
        params = {
            'q': query,
            'key': api_key,
            'cx': search_engine_id,
            'searchType': 'image',
            'num': min(10, num_images - images_downloaded),
            'start': start_index
        }
        
        response = None
        try:
            response = session.get(base_url, params=params, timeout=10)
            response.raise_for_status()
            search_results = response.json()
            
            if 'items' not in search_results:
                print("No more results available.")
                break
            
            for item in search_results['items']:
                try:
                    img_url = item['link']
                    img_response = session.get(img_url, timeout=10)
                    img_response.raise_for_status()
                    with open(f'{query}/{images_downloaded+1}.jpg', 'wb') as handler:
                        handler.write(img_response.content)
                    print(f"Downloaded image {images_downloaded+1}")
                    images_downloaded += 1
                    
                    if images_downloaded >= num_images:
                        break
                except requests.exceptions.RequestException as e:
                    print(f"Error downloading image: {e}")
                except Exception as e:
                    print(f"Unexpected error: {e}")
            
            start_index += 10
            backoff_time = 5  # Reset backoff time after a successful request
            time.sleep(1)  # To avoid hitting rate limits

        except requests.exceptions.RequestException as e:
            print(f"Error fetching search results: {e}")
            if response is not None and response.status_code == 429:  # Too many requests
                print(f"Rate limit exceeded. Retrying in {backoff_time} seconds...")
                time.sleep(backoff_time)
                backoff_time = min(backoff_time * 2, 60)  # Exponential backoff, max 60 seconds
            else:
                time.sleep(5)  # Wait before retrying for other errors

    print(f"Total images downloaded: {images_downloaded}")

def parse_args():
    parser = argparse.ArgumentParser(description="Download images from Google Custom Search.")
    parser.add_argument("--query", default="tomato leaf healthy", help="Search query and output folder name")
    parser.add_argument("--num-images", type=int, default=100, help="Number of images to download")
    parser.add_argument("--api-key", default=os.getenv("GOOGLE_API_KEY"), help="Google API key")
    parser.add_argument(
        "--search-engine-id",
        default=os.getenv("GOOGLE_SEARCH_ENGINE_ID"),
        help="Google Programmable Search Engine ID",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not args.api_key or not args.search_engine_id:
        raise SystemExit(
            "Missing credentials. Set GOOGLE_API_KEY and GOOGLE_SEARCH_ENGINE_ID "
            "or pass --api-key and --search-engine-id."
        )
    download_images(args.query, args.api_key, args.search_engine_id, args.num_images)
