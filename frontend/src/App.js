import React, { useState } from "react";
import axios from "axios";
import Navbar from "./components/Navbar";
import Hero from "./components/Hero";
import ProductGrid from "./components/ProductGrid";
import Footer from "./components/Footer";

// Configure Axios base URL for backend API
axios.defaults.baseURL = "http://127.0.0.1:8000";

export default function App() {
  const [recommendations, setRecommendations] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [searchTitle, setSearchTitle] = useState("Featured Collection");

  const handleSearch = async (query) => {
    const normalized = String(query || "").trim();
    if (!normalized) return;
    setLoading(true);
    setError(null);
    setSearchTitle(`Results for "${normalized}"`);
    try {
      const res = await axios.post("/search/text", { query: normalized });
      setRecommendations(res.data.results || []);
    } catch (err) {
      console.error(err);
      const message =
        err?.response?.data?.detail ||
        "Failed to fetch recommendations. Please try again.";
      setError(message);
    } finally {
      setLoading(false);
    }
  };

  const handleUpload = async (file) => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setSearchTitle("Visual Matches");

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await axios.post("/search/image", formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      // /search/image returns array directly, not wrapped in {results: []}
      setRecommendations(
        Array.isArray(res.data) ? res.data : res.data.results || [],
      );
    } catch (err) {
      console.error(err);
      setError("Failed to analyze image. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 font-sans text-slate-900 flex flex-col">
      <Navbar />

      <main className="flex-grow pt-16">
        <Hero
          onSearch={handleSearch}
          onUpload={handleUpload}
          isLoading={loading}
        />

        {error && (
          <div className="max-w-7xl mx-auto px-4 mt-8">
            <div
              className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded relative"
              role="alert"
            >
              <strong className="font-bold">Error: </strong>
              <span className="block sm:inline">{error}</span>
            </div>
          </div>
        )}

        {/* Results Section */}
        <div id="results">
          <ProductGrid products={recommendations} title={searchTitle} />
        </div>
      </main>

      <Footer />
    </div>
  );
}
