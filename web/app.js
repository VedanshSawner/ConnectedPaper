// App Global State
let networkInstance = null;
let currentTheme = 'dark';
let activeNodeId = null;
let currentSearchData = null;

// DOM Elements
const searchInput = document.getElementById('search-input');
const suggestionsBox = document.getElementById('suggestions-box');
const searchBtn = document.getElementById('search-btn');
const heroSec = document.getElementById('hero-sec');
const resultsSec = document.getElementById('results-sec');
const papersContainer = document.getElementById('papers-container');
const resultsCount = document.getElementById('results-count');
const themeBtn = document.getElementById('theme-btn');
const paperModal = document.getElementById('paper-modal');
const modalBody = document.getElementById('modal-body');

// 1. Theme Toggle Configuration
themeBtn.addEventListener('click', () => {
    if (currentTheme === 'dark') {
        document.documentElement.setAttribute('data-theme', 'light');
        currentTheme = 'light';
    } else {
        document.documentElement.removeAttribute('data-theme');
        currentTheme = 'dark';
    }
});

// 2. Character-by-character Autosuggestion Handler
searchInput.addEventListener('input', async (e) => {
    const val = e.target.value.trim();
    if (!val) {
        suggestionsBox.style.display = 'none';
        suggestionsBox.innerHTML = '';
        return;
    }

    try {
        const response = await fetch(`/api/suggest?q=${encodeURIComponent(val)}`);
        const suggestions = await response.json();
        
        if (suggestions.length === 0) {
            suggestionsBox.style.display = 'none';
            return;
        }

        renderSuggestions(suggestions, val);
    } catch (err) {
        console.error("Autocomplete fetch error: ", err);
    }
});

// Hide dropdown when clicking outside
document.addEventListener('click', (e) => {
    if (!searchInput.contains(e.target) && !suggestionsBox.contains(e.target)) {
        suggestionsBox.style.display = 'none';
    }
});

// Render suggestions helper
function renderSuggestions(list, query) {
    suggestionsBox.innerHTML = '';
    suggestionsBox.style.display = 'block';

    list.forEach(item => {
        const div = document.createElement('div');
        div.className = 'suggestion-item';
        div.onclick = () => {
            searchInput.value = item.title;
            suggestionsBox.style.display = 'none';
            runSearch(item.title);
        };

        const highlightText = (text, q) => {
            const index = text.toLowerCase().indexOf(q.toLowerCase());
            if (index >= 0) {
                return text.substring(0, index) + 
                       `<span class="suggestion-highlight">${text.substring(index, index + q.length)}</span>` + 
                       text.substring(index + q.length);
            }
            return text;
        };

        const firstAuthor = item.authors[0] ? item.authors[0] : 'Unknown Author';
        div.innerHTML = `
            <div class="suggestion-title">${highlightText(item.title, query)}</div>
            <div class="suggestion-meta">
                <span>👤 ${firstAuthor}</span>
                <span>📅 ${item.year || 'N/A'}</span>
                <span>🏛️ ${item.venue || 'N/A'}</span>
                <span>🔥 Citations: ${item.citationCount}</span>
            </div>
        `;
        suggestionsBox.appendChild(div);
    });
}

// 3. Search Operations
searchBtn.addEventListener('click', () => {
    const q = searchInput.value.trim();
    if (q) runSearch(q);
});

searchInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
        const q = searchInput.value.trim();
        if (q) {
            suggestionsBox.style.display = 'none';
            runSearch(q);
        }
    }
});

function runPreset(query) {
    searchInput.value = query;
    runSearch(query);
}

async function runSearch(query) {
    // Show Loading
    heroSec.classList.add('hidden');
    resultsSec.classList.remove('results-section'); // refresh layout
    resultsSec.classList.remove('hidden');
    resultsSec.classList.add('results-section');
    
    // Clear old data
    papersContainer.innerHTML = '<div class="canvas-placeholder"><div class="spinner"></div><p>Querying GraphRAG Engine...</p></div>';
    document.getElementById('network-canvas').innerHTML = `
        <div class="canvas-placeholder">
            <div class="spinner"></div>
            <p>Running Vector Search & Citation Expansion...</p>
        </div>
    `;

    try {
        const res = await fetch(`/api/search?q=${encodeURIComponent(query)}`);
        const data = await res.json();
        
        currentSearchData = data;
        renderSearchResults(data);
    } catch (err) {
        console.error("Search API failure: ", err);
        papersContainer.innerHTML = `<div class="canvas-placeholder"><p style="color: #ff7675;">Error executing search pipeline: ${err.message}</p></div>`;
    }
}

// Reset view
function resetToHome() {
    resultsSec.classList.add('hidden');
    resultsSec.classList.remove('results-section');
    heroSec.classList.remove('hidden');
    searchInput.value = '';
}

// Render papers list and network graph
function renderSearchResults(data) {
    try {
        const papers = data.papers;
        resultsCount.textContent = papers.length;
        papersContainer.innerHTML = '';

        if (papers.length === 0) {
            papersContainer.innerHTML = '<div class="canvas-placeholder"><p>No papers found matching the search criteria.</p></div>';
            document.getElementById('network-canvas').innerHTML = '<div class="canvas-placeholder"><p>Graph visualization unavailable.</p></div>';
            return;
        }

        // Render Cards
        papers.forEach((p, idx) => {
            const card = document.createElement('div');
            card.className = 'paper-card';
            card.id = `card-${p.paperId}`;
            card.onclick = () => focusNode(p.paperId);
            card.ondblclick = () => showPaperDetails(p.paperId);

            const authorsStr = (p.authors && p.authors.length > 0) 
                ? (p.authors.slice(0, 2).join(', ') + (p.authors.length > 2 ? ' et al.' : ''))
                : 'Unknown Authors';

            card.innerHTML = `
                <div class="card-rank">#${idx + 1}</div>
                <div class="paper-title">${p.title}</div>
                <div class="paper-meta">👤 ${authorsStr} • 📅 ${p.year || 'N/A'} • 🏛️ ${p.venue || 'N/A'}</div>
                <div class="paper-stats">
                    <span class="badge score" title="Composite Blended Rank Score">Score: ${p.blendedScore || p.score || 'N/A'}</span>
                    <span class="badge cit" title="Citation Count">Citations: ${p.citationCount}</span>
                    <span class="badge comm" title="Leiden Community Partition ID">Community #${p.communityId}</span>
                </div>
                <div class="paper-desc">${p.abstract || 'No abstract preview.'}</div>
            `;
            papersContainer.appendChild(card);
        });

        // Render vis-network graph
        renderGraph(data);
    } catch (err) {
        console.error("Error in renderSearchResults: ", err);
        papersContainer.innerHTML = `<div class="canvas-placeholder"><p style="color: #ff7675;">Error rendering results: ${err.message}</p></div>`;
    }
}

// Network visualizer rendering
function renderGraph(data) {
    try {
        const container = document.getElementById('network-canvas');
        
        if (typeof vis === 'undefined') {
            container.innerHTML = `
                <div class="canvas-placeholder">
                    <p style="color: #ff7675; text-align: center; padding: 20px;">
                        ⚠️ vis.js library failed to load.<br>
                        Please verify your internet connection (needed to load the library from unpkg.com CDN).
                    </p>
                </div>
            `;
            return;
        }

        const papers = data.papers;
        const edgesData = data.edges;
        container.innerHTML = '';

        const nodesArray = [];
        // Scale sizes dynamically using Math.sqrt of citationCount
        papers.forEach((p, index) => {
            const sourceStr = p.source ? String(p.source) : '';
            const isSeed = sourceStr.toLowerCase().includes('vector');
            const firstAuthor = (p.authors && p.authors[0]) ? p.authors[0].split(' ').pop() : 'Unknown';
            const label = `${firstAuthor}, ${p.year || 'N/A'}`;
            const size = Math.max(15, Math.min(50, Math.sqrt(p.citationCount || 0) * 2.8));

            // Hex Colors based on theme and role
            // Seeds get neon cyan/teal, graph expansion get royal purple
            const nodeColor = isSeed 
                ? { background: '#00f5d4', border: '#00b894', highlight: { background: '#00f5d4', border: '#7b2cbf' } }
                : { background: '#7b2cbf', border: '#5a189a', highlight: { background: '#7b2cbf', border: '#00f5d4' } };

            nodesArray.push({
                id: p.paperId,
                label: label,
                title: `<b>${p.title}</b><br>Citations: ${p.citationCount || 0}<br>Source: ${p.source || 'Unknown'}`,
                size: size,
                shape: 'dot',
                color: nodeColor,
                font: { color: currentTheme === 'dark' ? '#f1f2f6' : '#1e293b', size: 11, face: 'Inter' },
                borderWidth: index === 0 ? 4 : 1.5,
            });
        });

        const edgesArray = [];
        edgesData.forEach(edge => {
            edgesArray.push({
                from: edge.from,
                to: edge.to,
                width: 1.5,
                color: { color: currentTheme === 'dark' ? 'rgba(255,255,255,0.15)' : 'rgba(0,0,0,0.15)' },
                arrows: { to: { enabled: true, scaleFactor: 0.5 } }
            });
        });

        const nodes = new vis.DataSet(nodesArray);
        const edges = new vis.DataSet(edgesArray);

        const graphData = { nodes, edges };
        const options = {
            nodes: {
                shape: 'dot',
                scaling: { min: 10, max: 40 }
            },
            edges: {
                smooth: { type: 'continuous' }
            },
            physics: {
                solver: 'forceAtlas2Based',
                forceAtlas2Based: {
                    centralGravity: 0.015,
                    springLength: 100,
                    springConstant: 0.08,
                    damping: 0.4
                }
            },
            interaction: {
                hover: true,
                tooltipDelay: 200
            }
        };

        networkInstance = new vis.Network(container, graphData, options);

        // Click behavior syncing
        networkInstance.on("click", function (params) {
            if (params.nodes.length > 0) {
                highlightCard(params.nodes[0]);
            }
        });

        // Double click behavior for details modal
        networkInstance.on("doubleClick", function (params) {
            if (params.nodes.length > 0) {
                showPaperDetails(params.nodes[0]);
            }
        });
    } catch (err) {
        console.error("Error in renderGraph: ", err);
        const container = document.getElementById('network-canvas');
        container.innerHTML = `<div class="canvas-placeholder"><p style="color: #ff7675;">Failed to initialize network graph: ${err.message}</p></div>`;
    }
}

function focusNode(nodeId) {
    if (!networkInstance) return;
    
    networkInstance.selectNodes([nodeId]);
    networkInstance.focus(nodeId, {
        scale: 1.1,
        animation: { duration: 600, easingFunction: 'easeInOutQuad' }
    });
    highlightCard(nodeId);
}

function highlightCard(nodeId) {
    activeNodeId = nodeId;
    document.querySelectorAll('.paper-card').forEach(c => c.classList.remove('active'));
    
    const activeCard = document.getElementById(`card-${nodeId}`);
    if (activeCard) {
        activeCard.classList.add('active');
        activeCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
}

// 4. Detail Modal Handlers
function showPaperDetails(nodeId) {
    if (!currentSearchData) return;
    
    const paper = currentSearchData.papers.find(p => p.paperId === nodeId);
    if (!paper) return;

    modalBody.innerHTML = `
        <h2 class="modal-title">${paper.title}</h2>
        <div class="modal-authors">👤 ${paper.authors.join(', ')}</div>
        
        <div class="paper-stats" style="margin-bottom: 20px;">
            <span class="badge score">Score: ${paper.blendedScore || paper.score || 'N/A'}</span>
            <span class="badge cit">Citations: ${paper.citationCount}</span>
            <span class="badge comm">Community: #${paper.communityId}</span>
            <span class="badge" style="background: rgba(255,255,255,0.05); color: var(--text-secondary)">📅 Year: ${paper.year || 'N/A'}</span>
            <span class="badge" style="background: rgba(255,255,255,0.05); color: var(--text-secondary)">🏛️ Venue: ${paper.venue || 'N/A'}</span>
        </div>

        <div class="modal-section-title">Abstract</div>
        <p class="modal-abstract">${paper.abstract || 'No abstract text available in the dataset.'}</p>

        <div class="modal-section-title">Metadata Details</div>
        <div class="paper-meta" style="font-size: 13px;">
            <p><strong>Paper ID:</strong> <code>${paper.paperId}</code></p>
            <p style="margin-top: 4px;"><strong>RAG Retrieval Source:</strong> ${paper.source}</p>
        </div>
    `;

    paperModal.style.display = 'flex';
}

function closeModal() {
    paperModal.style.display = 'none';
}
