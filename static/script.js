document.addEventListener('DOMContentLoaded', function() {
    const recordBtn = document.getElementById('recordBtn');
    const stopBtn = document.getElementById('stopBtn');
    const refreshBtn = document.getElementById('refreshBtn');
    const statusDiv = document.getElementById('status');
    const searchInput = document.getElementById('searchInput');

    // Record button
    recordBtn.addEventListener('click', function() {
        fetch('/start_recording', { method: 'POST' })
            .then(response => response.json())
            .then(data => {
                showStatus(data.status, 'success');
                recordBtn.disabled = true;
                stopBtn.disabled = false;
            })
            .catch(error => showStatus('Error: ' + error, 'error'));
    });

    // Stop button
    stopBtn.addEventListener('click', function() {
        fetch('/stop_recording', { method: 'POST' })
            .then(response => response.json())
            .then(data => {
                showStatus(data.status, 'success');
                recordBtn.disabled = false;
                stopBtn.disabled = true;
                loadDetections();
            })
            .catch(error => showStatus('Error: ' + error, 'error'));
    });

    // Refresh button
    refreshBtn.addEventListener('click', loadDetections);

    // Search functionality
    searchInput.addEventListener('input', filterTable);

    // Load detections on page load
    loadDetections();
    setInterval(loadDetections, 5000); // Refresh every 5 seconds

    function showStatus(message, type) {
        statusDiv.className = 'status-message ' + type;
        statusDiv.textContent = message;
        setTimeout(() => {
            statusDiv.className = 'status-message';
            statusDiv.textContent = '';
        }, 5000);
    }

    function loadDetections() {
        fetch('/get_detections')
            .then(response => response.json())
            .then(data => {
                const tbody = document.getElementById('detectionsBody');
                const detections = data.detections;

                if (detections.length === 0) {
                    tbody.innerHTML = '<tr><td colspan="6" class="loading">No detections yet</td></tr>';
                    loadSummary();
                    return;
                }

                tbody.innerHTML = detections.map(d => `
                    <tr>
                        <td>${d.id}</td>
                        <td>${new Date(d.timestamp).toLocaleString()}</td>
                        <td><strong>${d.gender}</strong></td>
                        <td>${d.age}</td>
                        <td>${(d.gender_confidence * 100).toFixed(2)}%</td>
                        <td><small>${d.video_path.split('\\').pop() || 'N/A'}</small></td>
                    </tr>
                `).join('');

                loadSummary();
            })
            .catch(error => {
                console.error('Error loading detections:', error);
                document.getElementById('detectionsBody').innerHTML = 
                    '<tr><td colspan="6" class="loading">Error loading detections</td></tr>';
                loadSummary();
            });
    }

    function loadSummary() {
        fetch('/get_detection_summary')
            .then(response => response.json())
            .then(data => {
                const totalVideos = data.total_videos || 0;
                const totalDetections = data.total_detections || 0;
                const maleCount = data.overall.Male || 0;
                const femaleCount = data.overall.Female || 0;
                const unknownCount = data.overall.Unknown || 0;
                const total = maleCount + femaleCount + unknownCount;
                const malePercent = total ? ((maleCount / total) * 100).toFixed(1) : '0.0';
                const femalePercent = total ? ((femaleCount / total) * 100).toFixed(1) : '0.0';
                const unknownPercent = total ? ((unknownCount / total) * 100).toFixed(1) : '0.0';

                document.getElementById('totalVideos').textContent = totalVideos;
                document.getElementById('totalDetections').textContent = totalDetections;
                document.getElementById('maleCount').textContent = maleCount;
                document.getElementById('femaleCount').textContent = femaleCount;
                document.getElementById('unknownCount').textContent = unknownCount;
                document.getElementById('malePercent').textContent = `${malePercent}%`;
                document.getElementById('femalePercent').textContent = `${femalePercent}%`;
                document.getElementById('unknownPercent').textContent = `${unknownPercent}%`;

                const summaryMessage = document.getElementById('summaryMessage');
                if (total === 0) {
                    summaryMessage.textContent = 'No detections have been recorded yet.';
                } else {
                    summaryMessage.textContent = 'Totals and percentages are calculated from all recorded detections.';
                }
            })
            .catch(error => {
                console.error('Error loading summary:', error);
                document.getElementById('summaryMessage').textContent = 'Unable to load summary data.';
            });
    }

    function filterTable() {
        const searchTerm = searchInput.value.toLowerCase();
        const rows = document.querySelectorAll('#detectionsTable tbody tr');

        rows.forEach(row => {
            const text = row.textContent.toLowerCase();
            row.style.display = text.includes(searchTerm) ? '' : 'none';
        });
    }
});
