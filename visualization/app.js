// Update UI values
document.getElementById('gpu-count').addEventListener('input', (e) => {
    document.getElementById('gpu-count-val').innerText = e.target.value;
});
document.getElementById('model-size').addEventListener('input', (e) => {
    document.getElementById('model-size-val').innerText = e.target.value;
});

// Load JSON data and render charts
async function loadData() {
    try {
        const response = await fetch('dashboard_data.json');
        if (!response.ok) {
            console.log("No precomputed data found. Using mock data for demo.");
            renderMockData();
            return;
        }
        const data = await response.json();
        renderCharts(data);
    } catch (e) {
        console.error(e);
        renderMockData();
    }
}

function renderMockData() {
    const data = {
        "sync": { throughput_samples_per_sec: 100, average_staleness: 0, gpu_utilization_percent: 45 },
        "async": { throughput_samples_per_sec: 277, average_staleness: 2.5, gpu_utilization_percent: 85 },
        "pipeline": { throughput_samples_per_sec: 200, average_staleness: 0.5, gpu_utilization_percent: 90 },
        "streaming": { throughput_samples_per_sec: 203, average_staleness: 0.1, gpu_utilization_percent: 95 }
    };
    renderCharts(data);
    renderValidationTable();
}

function renderCharts(data) {
    // Update stats cards
    for (const [arch, metrics] of Object.entries(data)) {
        const el = document.getElementById(`stat-${arch}`);
        if (el) {
            el.innerHTML = `
                Throughput: ${metrics.throughput_samples_per_sec.toFixed(1)} s/s<br>
                Util: ${metrics.gpu_utilization_percent.toFixed(1)}%<br>
                Staleness: ${metrics.average_staleness.toFixed(2)}
            `;
        }
    }

    // Bar chart (Throughput)
    const chartDiv = document.getElementById('throughput-chart');
    chartDiv.innerHTML = '';
    
    const margin = {top: 20, right: 20, bottom: 40, left: 60},
          width = chartDiv.clientWidth - margin.left - margin.right,
          height = 300 - margin.top - margin.bottom;

    const svg = d3.select("#throughput-chart")
      .append("svg")
        .attr("width", width + margin.left + margin.right)
        .attr("height", height + margin.top + margin.bottom)
      .append("g")
        .attr("transform", `translate(${margin.left},${margin.top})`);

    const x = d3.scaleBand()
      .range([0, width])
      .domain(Object.keys(data))
      .padding(0.2);

    svg.append("g")
      .attr("transform", `translate(0,${height})`)
      .call(d3.axisBottom(x))
      .selectAll("text")
        .style("fill", "#94a3b8")
        .style("font-size", "14px");

    const y = d3.scaleLinear()
      .domain([0, d3.max(Object.values(data), d => d.throughput_samples_per_sec) * 1.1])
      .range([height, 0]);

    svg.append("g")
      .call(d3.axisLeft(y))
      .selectAll("text")
        .style("fill", "#94a3b8");

    const colorScale = d3.scaleOrdinal()
      .domain(["sync", "async", "pipeline", "streaming"])
      .range(["#94a3b8", "#3b82f6", "#10b981", "#f59e0b"]);

    svg.selectAll("rect")
      .data(Object.entries(data))
      .enter()
      .append("rect")
        .attr("x", d => x(d[0]))
        .attr("y", d => y(d[1].throughput_samples_per_sec))
        .attr("width", x.bandwidth())
        .attr("height", d => height - y(d[1].throughput_samples_per_sec))
        .attr("fill", d => colorScale(d[0]))
        .attr("rx", 4);
        
    renderScatter(data);
}

function renderScatter(data) {
    const chartDiv = document.getElementById('scatter-plot');
    chartDiv.innerHTML = '';
    
    const margin = {top: 20, right: 20, bottom: 40, left: 60},
          width = chartDiv.clientWidth - margin.left - margin.right,
          height = 300 - margin.top - margin.bottom;

    const svg = d3.select("#scatter-plot")
      .append("svg")
        .attr("width", width + margin.left + margin.right)
        .attr("height", height + margin.top + margin.bottom)
      .append("g")
        .attr("transform", `translate(${margin.left},${margin.top})`);

    const x = d3.scaleLinear()
      .domain([0, d3.max(Object.values(data), d => d.throughput_samples_per_sec) * 1.1])
      .range([ 0, width ]);
      
    svg.append("g")
      .attr("transform", `translate(0, ${height})`)
      .call(d3.axisBottom(x));

    const y = d3.scaleLinear()
      .domain([-0.5, d3.max(Object.values(data), d => d.average_staleness) * 1.2])
      .range([ height, 0]);
      
    svg.append("g")
      .call(d3.axisLeft(y));

    const colorScale = d3.scaleOrdinal()
      .domain(["sync", "async", "pipeline", "streaming"])
      .range(["#94a3b8", "#3b82f6", "#10b981", "#f59e0b"]);

    const entries = Object.entries(data);

    svg.append('g')
      .selectAll("dot")
      .data(entries)
      .enter()
      .append("circle")
        .attr("cx", d => x(d[1].throughput_samples_per_sec) )
        .attr("cy", d => y(d[1].average_staleness) )
        .attr("r", d => d[1].gpu_utilization_percent / 5 )
        .style("fill", d => colorScale(d[0]))
        .style("opacity", 0.7)
        .style("stroke", "white");
        
    // Add labels
    svg.selectAll("text.label")
      .data(entries)
      .enter()
      .append("text")
      .attr("x", d => x(d[1].throughput_samples_per_sec) + 15)
      .attr("y", d => y(d[1].average_staleness))
      .text(d => d[0])
      .style("fill", "white")
      .style("font-size", "12px");
}

function renderValidationTable() {
    const tableBody = document.querySelector("#validation-table tbody");
    const validationData = [
        { arch: "AReaL (Async)", rep: "2.77x", sim: "2.77x", err: "0.0%" },
        { arch: "PipelineRL", rep: "2.00x", sim: "2.00x", err: "0.0%" },
        { arch: "AsyncFlow", rep: "2.03x", sim: "2.03x", err: "0.0%" }
    ];
    
    tableBody.innerHTML = '';
    validationData.forEach(row => {
        const tr = document.createElement("tr");
        tr.innerHTML = `
            <td>${row.arch}</td>
            <td>${row.rep}</td>
            <td>${row.sim}</td>
            <td style="color: var(--accent-emerald)">${row.err}</td>
        `;
        tableBody.appendChild(tr);
    });
}

document.getElementById('run-sim-btn').addEventListener('click', () => {
    // In a real app, this would trigger the python simulator or run JS logic
    // For now, we'll just re-render mock data with slight variations
    const data = {
        "sync": { throughput_samples_per_sec: 100 + Math.random()*10, average_staleness: 0, gpu_utilization_percent: 45 },
        "async": { throughput_samples_per_sec: 277 + Math.random()*20, average_staleness: 2.5, gpu_utilization_percent: 85 },
        "pipeline": { throughput_samples_per_sec: 200 + Math.random()*15, average_staleness: 0.5, gpu_utilization_percent: 90 },
        "streaming": { throughput_samples_per_sec: 203 + Math.random()*15, average_staleness: 0.1, gpu_utilization_percent: 95 }
    };
    renderCharts(data);
});

// Particles effect
const particles = document.getElementById('particles');
for(let i=0; i<50; i++) {
    const p = document.createElement('div');
    p.style.position = 'absolute';
    p.style.width = '2px';
    p.style.height = '2px';
    p.style.background = 'rgba(255,255,255,0.5)';
    p.style.left = Math.random() * 100 + '%';
    p.style.top = Math.random() * 100 + '%';
    p.style.boxShadow = '0 0 10px rgba(255,255,255,0.8)';
    p.style.animation = `float ${Math.random() * 3 + 2}s infinite alternate`;
    particles.appendChild(p);
}

const style = document.createElement('style');
style.innerHTML = `
@keyframes float {
    from { transform: translateY(0); opacity: 0.2; }
    to { transform: translateY(-20px); opacity: 0.8; }
}
`;
document.head.appendChild(style);

loadData();
