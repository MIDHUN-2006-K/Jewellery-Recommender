import React, { useState } from 'react';
import { Search, Upload, Loader2, Sparkles, Diamond } from 'lucide-react';

export default function Hero({ onSearch, onUpload, isLoading }) {
    const [query, setQuery] = useState('');
    const [isDragOver, setIsDragOver] = useState(false);

    const handleSearch = (e) => {
        e.preventDefault();
        if (query.trim()) {
            onSearch(query);
        }
    };

    const handleFileChange = (e) => {
        if (e.target.files && e.target.files[0]) {
            onUpload(e.target.files[0]);
        }
    };

    const handleDrop = (e) => {
        e.preventDefault();
        setIsDragOver(false);
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            onUpload(e.dataTransfer.files[0]);
        }
    };

    return (
        <div className="relative bg-primary text-white min-h-[90vh] flex items-center justify-center overflow-hidden">
            {/* Background Overlay or Image */}
            <div className="absolute inset-0 z-0">
                <div className="absolute inset-0 bg-gradient-to-br from-[#1a1a1a] via-[#0d0d0d] to-black opacity-90"></div>
                {/* Decorative pattern */}
                <div className="absolute inset-0 opacity-5 bg-[url('https://www.transparenttextures.com/patterns/cubes.png')]"></div>
            </div>

            <div className="relative z-10 max-w-4xl mx-auto px-4 text-center">
                {/* Animated Badge */}
                <div className="inline-flex items-center space-x-2 bg-white/5 text-accent px-4 py-1.5 rounded-full border border-accent/30 mb-8 animate-fade-in backdrop-blur-sm">
                    <Diamond size={14} />
                    <span className="text-xs font-semibold tracking-[0.2em] uppercase">AI-Powered Elegance</span>
                </div>

                <h1 className="text-5xl md:text-7xl font-serif font-medium mb-6 tracking-tight leading-tight animate-slide-up text-white">
                    Discover Jewelry That <br />
                    <span className="italic text-accent">
                        Matches Your Soul
                    </span>
                </h1>

                <p className="text-lg text-secondary mb-12 max-w-xl mx-auto font-light animate-slide-up leading-relaxed" style={{ animationDelay: '0.2s' }}>
                    Upload an image or describe your dream piece. Our advanced AI will curate a collection of timeless perfection just for you.
                </p>

                {/* Search Box */}
                <div className="bg-white/5 backdrop-blur-md p-2 rounded-xl shadow-2xl border border-white/10 max-w-2xl mx-auto animate-slide-up transition-all focus-within:border-accent/50 focus-within:ring-1 ring-accent/50" style={{ animationDelay: '0.4s' }}>
                    <form onSubmit={handleSearch} className="flex items-center">
                        <div className="flex-1 relative group">
                            <Search className="absolute left-6 top-1/2 -translate-y-1/2 text-gray-500 group-focus-within:text-accent transition-colors" />
                            <input
                                type="text"
                                placeholder="Describe your desire (e.g., 'gold necklace')..."
                                className="w-full bg-transparent border-none text-white placeholder-gray-500 pl-14 pr-4 py-4 focus:outline-none focus:ring-0 text-lg font-light"
                                value={query}
                                onChange={(e) => setQuery(e.target.value)}
                            />
                        </div>

                        <div className="h-8 w-px bg-white/10 mx-2"></div>

                        {/* Upload Button */}
                        <label
                            onDragOver={(e) => { e.preventDefault(); setIsDragOver(true); }}
                            onDragLeave={() => setIsDragOver(false)}
                            onDrop={handleDrop}
                            className={`cursor-pointer px-6 py-4 rounded-lg flex items-center justify-center transition-all ${isDragOver ? 'bg-accent/20 text-accent' : 'hover:bg-white/5 text-gray-400 hover:text-white'}`}
                            title="Upload Image"
                        >
                            <input type="file" className="hidden" accept="image/*" onChange={handleFileChange} />
                            <Upload size={20} />
                        </label>

                        <button
                            type="submit"
                            disabled={isLoading}
                            className="ml-2 bg-accent hover:bg-accent-dark text-black font-semibold py-3 px-8 rounded-lg transition-all transform hover:scale-[1.02] disabled:opacity-50 disabled:cursor-not-allowed flex items-center shadow-[0_0_20px_rgba(201,162,77,0.3)]"
                        >
                            {isLoading ? <Loader2 className="animate-spin" /> : 'Find Gems'}
                        </button>
                    </form>
                </div>

                {/* Categories / Quick Links */}
                <div className="mt-12 flex flex-wrap justify-center gap-6 text-sm text-gray-500 animate-slide-up font-medium tracking-wide uppercase" style={{ animationDelay: '0.6s' }}>
                    <span className="text-gray-600">Try:</span>
                    {['Vintage Rings', 'Diamond Necklace'].map((tag) => (
                        <button
                            key={tag}
                            onClick={() => { setQuery(tag); onSearch(tag); }}
                            className="hover:text-accent transition-colors border-b border-transparent hover:border-accent pb-0.5"
                        >
                            {tag}
                        </button>
                    ))}
                </div>
            </div>
        </div>
    );
}
