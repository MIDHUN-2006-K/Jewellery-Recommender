# Multimodal Jewelry Recommendation System

This project is a React + FastAPI application that recommends jewelry based on text queries or image uploads.

## Prerequisites

- Node.js (v14+)
- Python (v3.8+)

## Setup

### Backend

1. Navigate to the `backend` directory.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the server:
   ```bash
   python -m uvicorn app.main:app --reload
   ```
   The backend will start at `http://localhost:8000`.

### Frontend

1. Navigate to the `frontend` directory.
2. Install dependencies:
   ```bash
   npm install
   ```
3. Start the development server:
   ```bash
   npm start
   ```
   The frontend will open at `http://localhost:3000`.

## Features

- **Text Search**: Describe the jewelry you want (e.g., "gold emerald ring").
- **Visual Search**: Upload an image to find similar items.
- **Multimodal**: Combine text and image for refined results.
- **Image Rendering**: Images are served directly from the backend.
