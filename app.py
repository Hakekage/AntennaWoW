import os
import json
import gzip
import math
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template, send_file, send_from_directory
from flask_cors import CORS
import folium
from io import BytesIO, StringIO
import requests
import tempfile

app = Flask(__name__, static_folder='public', static_url_path='')
CORS(app)

# ---------------------------------------------------------
# CONFIGURAZIONE - MANTENIAMO QUELLA ORIGINALE
# ---------------------------------------------------------
CSV_GZ_PATH = os.path.join(os.path.dirname(__file__), 'data', '222.csv.gz')
MAX_ANTENNAS = 5000
DEFAULT_RADIUS_M = 50000
ENABLE_HEATMAP = True
HEATMAP_OPACITY = 0.3

TECH_PARAMS = {
    "2G": {
        "tx_power": -30,
        "path_loss": 3.8,
        "frequency": 900,
        "color": "#0010FF",
        "max_range_factor": 1.2,
        "priority": 1,
        "marker": "#0010FF"
    },
    "3G": {
        "tx_power": -38,
        "path_loss": 3.3,
        "frequency": 2100,
        "color": "#FF5500",
        "max_range_factor": 1.0,
        "priority": 2,
        "marker": "#FF5500"
    },
    "4G": {
        "tx_power": -42,
        "path_loss": 3.0,
        "frequency": 2600,
        "color": "#00FF22",
        "max_range_factor": 0.8,
        "priority": 3,
        "marker": "#00FF22"
    },
    "5G": {
        "tx_power": -48,
        "path_loss": 2.5,
        "frequency": 3500,
        "color": "#FF00CC",
        "max_range_factor": 0.5,
        "priority": 4,
        "marker": "#FF00CC"
    },
    "unknown": {
        "tx_power": -40,
        "path_loss": 3.0,
        "frequency": 2000,
        "color": "#777777",
        "max_range_factor": 1.0,
        "priority": 5,
        "marker": "#777777"
    }
}

# ---------------------------------------------------------
# UTILS - PRESE DIRETTAMENTE DAL TUO CODICE
# ---------------------------------------------------------
def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))

def estimate_technology_improved(cell_id, range_m):
    """ESATTAMENTE come nel tuo codice originale"""
    cell_str = str(cell_id)
    if range_m < 800 and (cell_id > 1000000 or (len(cell_str) > 6 and cell_str.startswith('3'))):
        return "5G"
    elif 800 <= range_m <= 15000 and (10000 <= cell_id < 1000000):
        return "4G"
    elif 5000 <= range_m <= 20000 and (1000 <= cell_id < 10000):
        return "3G"
    elif range_m > 10000 and cell_id < 1000:
        return "2G"
    else:
        if range_m < 1000:
            return "5G"
        elif range_m < 5000:
            return "4G"
        elif range_m < 15000:
            return "3G"
        else:
            return "2G"

def calculate_signal_at_distance(distance_m, tx_power, path_loss, frequency_mhz=None):
    if distance_m < 1:
        distance_m = 1
    path_loss_db = 10 * path_loss * math.log10(distance_m)
    freq_loss = 0
    if frequency_mhz:
        freq_factor = math.log10(frequency_mhz / 900)
        freq_loss = 8 * freq_factor
    obstacle_loss = np.random.uniform(0, 10)
    return tx_power - path_loss_db - freq_loss - obstacle_loss

def get_antennas(lat, lon, radius_m=DEFAULT_RADIUS_M, technology="all"):
    """Versione ottimizzata per Vercel"""
    print(f"🔍 Ricerca antenne attorno a ({lat}, {lon}) - Raggio: {radius_m/1000}km")
    
    antennas = []
    tech_stats = {}
    
    try:
        # Leggi il CSV.gz in chunk
        chunk_size = 100000
        rows_processed = 0
        
        for chunk in pd.read_csv(
            CSV_GZ_PATH,
            compression='gzip',
            chunksize=chunk_size,
            low_memory=False,
            usecols=['lat', 'lon', 'range', 'cid', 'mcc', 'mnc'],
            dtype={'lat': 'float32', 'lon': 'float32', 'range': 'float32', 'cid': 'Int64'}
        ):
            # Filtra per latitudine approssimativa (ottimizzazione)
            lat_filter = (chunk['lat'] >= lat - 1) & (chunk['lat'] <= lat + 1)
            lon_filter = (chunk['lon'] >= lon - 1) & (chunk['lon'] <= lon + 1)
            chunk = chunk[lat_filter & lon_filter]
            
            if len(chunk) == 0:
                rows_processed += chunk_size
                continue
            
            # Calcola distanze
            chunk['distance_m'] = np.vectorize(haversine)(lat, lon, chunk['lat'], chunk['lon'])
            
            # Filtra per raggio
            chunk = chunk[chunk['distance_m'] <= radius_m]
            
            if len(chunk) == 0:
                rows_processed += chunk_size
                continue
            
            # Processa ogni antenna
            for _, row in chunk.iterrows():
                tech = estimate_technology_improved(
                    int(row['cid']) if pd.notnull(row['cid']) else 0,
                    float(row['range'])
                )
                
                # Filtra per tecnologia se specificata
                if technology != "all" and tech != technology:
                    continue
                
                params = TECH_PARAMS.get(tech, TECH_PARAMS["unknown"])
                adjusted_range = float(row['range']) * params['max_range_factor']
                
                antenna_data = {
                    "lat": float(row['lat']),
                    "lon": float(row['lon']),
                    "range_m": adjusted_range,
                    "technology": tech,
                    "cell_id": int(row['cid']) if pd.notnull(row['cid']) else 0,
                    "distance_m": float(row['distance_m']),
                    "original_range": float(row['range']),
                    "color": params['marker'],
                    "signal_1km": calculate_signal_at_distance(
                        1000,
                        params['tx_power'],
                        params['path_loss'],
                        params['frequency']
                    ),
                    "mcc": int(row['mcc']) if pd.notnull(row['mcc']) else 0,
                    "mnc": int(row['mnc']) if pd.notnull(row['mnc']) else 0
                }
                
                antennas.append(antenna_data)
                
                # Aggiorna statistiche
                if tech not in tech_stats:
                    tech_stats[tech] = 0
                tech_stats[tech] += 1
            
            rows_processed += chunk_size
            
            # Limita il numero di antenne
            if len(antennas) >= MAX_ANTENNAS:
                print(f"⚠️ Raggiunto limite massimo di {MAX_ANTENNAS} antenne")
                break
            
            if rows_processed % 500000 == 0:
                print(f"  Processate {rows_processed:,} righe, trovate {len(antennas):,} antenne")
        
        print(f"✅ Ricerca completata: {len(antennas):,} antenne trovate")
        print(f"📊 Distribuzione: {tech_stats}")
        
    except Exception as e:
        print(f"❌ Errore nella ricerca: {str(e)}")
        import traceback
        traceback.print_exc()
    
    return antennas, tech_stats

# ---------------------------------------------------------
# ROTTE WEB - INTERFACCIA UTENTE
# ---------------------------------------------------------
@app.route('/')
def home():
    """Pagina principale con GUI interattiva"""
    return send_from_directory('public', 'index.html')

@app.route('/gui')
def gui():
    """Pagina con GUI avanzata (simile al tuo script originale)"""
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>📡 Antenna Visualizer - GUI Avanzata</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                max-width: 800px;
                margin: 0 auto;
                padding: 20px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                color: white;
            }
            .container {
                background: rgba(255, 255, 255, 0.95);
                padding: 30px;
                border-radius: 15px;
                color: #333;
                box-shadow: 0 15px 35px rgba(0,0,0,0.3);
            }
            h1 {
                color: #2c3e50;
                text-align: center;
                margin-bottom: 30px;
            }
            .form-group {
                margin-bottom: 20px;
            }
            label {
                display: block;
                margin-bottom: 8px;
                font-weight: bold;
                color: #34495e;
            }
            input, select {
                width: 100%;
                padding: 12px;
                border: 2px solid #ddd;
                border-radius: 8px;
                font-size: 16px;
                margin-bottom: 10px;
            }
            button {
                background: #3498db;
                color: white;
                border: none;
                padding: 15px 30px;
                border-radius: 8px;
                font-size: 16px;
                cursor: pointer;
                width: 100%;
                margin-top: 20px;
                font-weight: bold;
                transition: all 0.3s;
            }
            button:hover {
                background: #2980b9;
                transform: translateY(-2px);
                box-shadow: 0 5px 15px rgba(0,0,0,0.2);
            }
            .result {
                margin-top: 30px;
                padding: 20px;
                background: #f8f9fa;
                border-radius: 8px;
                display: none;
            }
            .tech-badge {
                display: inline-block;
                padding: 5px 10px;
                margin: 5px;
                border-radius: 15px;
                font-size: 12px;
                font-weight: bold;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>📡 Visualizzatore Antenne - GUI Avanzata</h1>
            
            <div class="form-group">
                <label for="city">Città:</label>
                <input type="text" id="city" placeholder="Es: Roma, Milano, Palazzolo sull'Oglio" value="Palazzolo sull'Oglio">
                <button onclick="geocodeCity()" style="background: #2ecc71; padding: 10px; margin: 0; width: auto;">📍 Cerca Coordinate</button>
            </div>
            
            <div class="form-group">
                <label>Coordinate:</label>
                <div style="display: flex; gap: 10px;">
                    <input type="number" id="lat" placeholder="Latitudine" step="0.000001" value="45.595">
                    <input type="number" id="lon" placeholder="Longitudine" step="0.000001" value="9.881">
                </div>
            </div>
            
            <div class="form-group">
                <label>Tecnologia:</label>
                <select id="tech">
                    <option value="all">🌍 Tutte le tecnologie</option>
                    <option value="2G">🔵 2G (Blu - Portata Lunga)</option>
                    <option value="3G">🟠 3G (Arancione - Portata Media)</option>
                    <option value="4G">🟢 4G (Verde - Portata Corta)</option>
                    <option value="5G">🟣 5G (Viola - Portata Molto Corta)</option>
                </select>
            </div>
            
            <div class="form-group">
                <label>Raggio di ricerca: <span id="radius-value">50</span> km</label>
                <input type="range" id="radius" min="10" max="100" value="50">
            </div>
            
            <div class="form-group">
                <label>Opzioni:</label>
                <div>
                    <input type="checkbox" id="heatmap" checked>
                    <label for="heatmap" style="display: inline; margin-left: 5px;">Mostra cerchi di copertura</label>
                </div>
                <div>
                    <input type="checkbox" id="cluster" checked>
                    <label for="cluster" style="display: inline; margin-left: 5px;">Usa clustering per marker</label>
                </div>
            </div>
            
            <button onclick="searchAntennas()">🔍 Cerca Antenne</button>
            
            <div id="result" class="result">
                <h3>📊 Risultati</h3>
                <p>Antenne trovate: <span id="antenna-count">0</span></p>
                <div id="tech-stats"></div>
                <div id="map-link" style="margin-top: 15px;"></div>
            </div>
        </div>
        
        <script>
            // Aggiorna valore slider
            document.getElementById('radius').addEventListener('input', function(e) {
                document.getElementById('radius-value').textContent = e.target.value;
            });
            
            async function geocodeCity() {
                const city = document.getElementById('city').value;
                if (!city) return alert('Inserisci una città');
                
                const response = await fetch(`/api/geocode?city=${encodeURIComponent(city)}`);
                const data = await response.json();
                
                if (data.lat && data.lon) {
                    document.getElementById('lat').value = data.lat;
                    document.getElementById('lon').value = data.lon;
                    alert(`Coordinate trovate: ${data.lat}, ${data.lon}`);
                } else {
                    alert('Città non trovata');
                }
            }
            
            async function searchAntennas() {
                const lat = document.getElementById('lat').value;
                const lon = document.getElementById('lon').value;
                const radius = document.getElementById('radius').value;
                const tech = document.getElementById('tech').value;
                
                const response = await fetch(`/api/search?lat=${lat}&lon=${lon}&radius=${radius}&tech=${tech}`);
                const data = await response.json();
                
                if (data.status === 'success') {
                    document.getElementById('antenna-count').textContent = data.count;
                    document.getElementById('result').style.display = 'block';
                    
                    // Mostra statistiche per tecnologia
                    let techHtml = '';
                    for (const [tech, count] of Object.entries(data.tech_stats)) {
                        const colors = {
                            '2G': '#0010FF',
                            '3G': '#FF5500', 
                            '4G': '#00FF22',
                            '5G': '#FF00CC'
                        };
                        techHtml += `<span class="tech-badge" style="background: ${colors[tech] || '#777'}; color: white;">${tech}: ${count}</span>`;
                    }
                    document.getElementById('tech-stats').innerHTML = techHtml;
                    
                    // Link alla mappa interattiva
                    document.getElementById('map-link').innerHTML = 
                        `<a href="/map?lat=${lat}&lon=${lon}&radius=${radius}&tech=${tech}" target="_blank" 
                           style="background: #3498db; color: white; padding: 10px 20px; border-radius: 5px; text-decoration: none;">
                            🗺️ Apri Mappa Interattiva
                        </a>`;
                } else {
                    alert('Errore: ' + data.message);
                }
            }
        </script>
    </body>
    </html>
    '''

@app.route('/map')
def interactive_map():
    """Mappa interattiva con Leaflet"""
    lat = request.args.get('lat', '45.595')
    lon = request.args.get('lon', '9.881')
    radius = request.args.get('radius', '50')
    tech = request.args.get('tech', 'all')
    
    return f'''
    <!DOCTYPE html>
    <html>
    <head>
        <title>🗺️ Mappa Antenne</title>
        <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
        <style>
            body {{ margin: 0; padding: 0; }}
            #map {{ height: 100vh; width: 100vw; }}
            .control-panel {{
                position: fixed;
                top: 20px;
                right: 20px;
                background: white;
                padding: 15px;
                border-radius: 10px;
                box-shadow: 0 5px 15px rgba(0,0,0,0.3);
                z-index: 1000;
                max-width: 300px;
            }}
        </style>
    </head>
    <body>
        <div id="map"></div>
        
        <div class="control-panel">
            <h3 style="margin-top: 0;">📍 Configurazione</h3>
            <p><strong>Coordinate:</strong> {lat}, {lon}</p>
            <p><strong>Raggio:</strong> {radius} km</p>
            <p><strong>Tecnologia:</strong> {tech}</p>
            <button onclick="loadAntennas()" style="background: #3498db; color: white; border: none; padding: 10px; width: 100%; border-radius: 5px; cursor: pointer;">
                🔍 Carica Antenne
            </button>
        </div>
        
        <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
        <script>
            const map = L.map('map').setView([{lat}, {lon}], 12);
            L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
                attribution: '© OpenStreetMap'
            }}).addTo(map);
            
            // Aggiungi cerchio area di ricerca
            L.circle([{lat}, {lon}], {{
                radius: {radius} * 1000,
                color: '#3498db',
                fillColor: '#3498db',
                fillOpacity: 0.1,
                weight: 2
            }}).addTo(map).bindPopup('🔍 Area di ricerca: {radius} km');
            
            async function loadAntennas() {{
                const response = await fetch(`/api/search?lat=${{{lat}}}&lon=${{{lon}}}&radius=${{{radius}}}&tech=${{{tech}}}`);
                const data = await response.json();
                
                if (data.status === 'success') {{
                    // Colori per tecnologia
                    const colors = {{
                        '2G': '#0010FF',
                        '3G': '#FF5500',
                        '4G': '#00FF22',
                        '5G': '#FF00CC'
                    }};
                    
                    // Aggiungi ogni antenna alla mappa
                    data.antennas.forEach(antenna => {{
                        const color = colors[antenna.technology] || '#777';
                        
                        // Marker
                        const marker = L.circleMarker([antenna.lat, antenna.lon], {{
                            radius: 6,
                            fillColor: color,
                            color: 'white',
                            weight: 2,
                            fillOpacity: 0.8
                        }}).addTo(map);
                        
                        // Popup
                        marker.bindPopup(`
                            <div style="min-width: 250px;">
                                <h3 style="color: ${{color}};">📡 ${{antenna.technology}}</h3>
                                <p><b>Portata:</b> ${{(antenna.range_m/1000).toFixed(1)}} km</p>
                                <p><b>Distanza:</b> ${{(antenna.distance_m/1000).toFixed(1)}} km</p>
                                <p><b>Cell ID:</b> ${{antenna.cell_id}}</p>
                            </div>
                        `);
                    }});
                    
                    alert(`Caricate ${{data.count}} antenne`);
                }}
            }}
            
            // Carica automaticamente
            setTimeout(loadAntennas, 1000);
        </script>
    </body>
    </html>
    '''

# ---------------------------------------------------------
# API ENDPOINTS
# ---------------------------------------------------------
@app.route('/api/geocode', methods=['GET'])
def api_geocode():
    """Geocoding API"""
    city = request.args.get('city', '')
    
    if not city:
        return jsonify({"error": "Specifica una città"}), 400
    
    try:
        url = f"https://nominatim.openstreetmap.org/search?q={city}, Italia&format=json&limit=1"
        headers = {"User-Agent": "AntennaVisualizer/1.0"}
        
        response = requests.get(url, headers=headers, timeout=10)
        data = response.json()
        
        if data:
            return jsonify({
                "lat": float(data[0]["lat"]),
                "lon": float(data[0]["lon"]),
                "display_name": data[0]["display_name"],
                "status": "success"
            })
        else:
            return jsonify({"status": "error", "message": "Città non trovata"})
            
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route('/api/search', methods=['GET'])
def api_search():
    """Ricerca antenne API"""
    try:
        lat = float(request.args.get('lat', 45.595))
        lon = float(request.args.get('lon', 9.881))
        radius_km = float(request.args.get('radius', 50))
        technology = request.args.get('tech', 'all')
        
        radius_m = radius_km * 1000
        
        # Cerca antenne
        antennas, tech_stats = get_antennas(lat, lon, radius_m, technology)
        
        return jsonify({
            "status": "success",
            "count": len(antennas),
            "center": {"lat": lat, "lon": lon},
            "radius_km": radius_km,
            "technology": technology,
            "antennas": antennas[:1000],  # Limita a 1000 per performance
            "tech_stats": tech_stats
        })
        
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route('/api/generate_map', methods=['POST'])
def api_generate_map():
    """Genera mappa HTML completa"""
    try:
        data = request.json
        antennas = data.get('antennas', [])
        center_lat = data.get('center_lat', 45.595)
        center_lon = data.get('center_lon', 9.881)
        radius_km = data.get('radius_km', 50)
        technology = data.get('technology', 'all')
        
        # Crea mappa Folium (come nel tuo script originale)
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=11,
            tiles='OpenStreetMap',
            control_scale=True
        )
        
        # Layer alternativi
        folium.TileLayer(
            'CartoDB dark_matter',
            name="🌙 Mappa Scura",
            attr='© OpenStreetMap, CARTO'
        ).add_to(m)
        
        folium.TileLayer(
            'CartoDB positron',
            name="☀️ Mappa Chiara",
            attr='© OpenStreetMap, CARTO'
        ).add_to(m)
        
        # Cerchio area di ricerca
        folium.Circle(
            location=[center_lat, center_lon],
            radius=radius_km * 1000,
            color="#4285F4",
            fill=True,
            fill_opacity=0.02,
            weight=1,
            opacity=0.15,
            popup=f"🔍 Area di ricerca: {radius_km} km"
        ).add_to(m)
        
        # Marker posizione centrale
        folium.Marker(
            location=[center_lat, center_lon],
            popup="📍 <b>Posizione centrale</b>",
            icon=folium.Icon(color="blue", icon="home", prefix="fa")
        ).add_to(m)
        
        # Aggiungi antenne
        for ant in antennas[:500]:  # Limita per performance
            tech = ant.get('technology', 'unknown')
            color = ant.get('color', '#777777')
            
            # Popup dettagliato
            popup_html = f"""
                <div style="font-family: Arial; max-width: 300px;">
                    <div style="background: {color}; color: white; padding: 10px; border-radius: 5px 5px 0 0; margin: -10px -10px 10px -10px;">
                        <h3 style="margin: 0; text-align: center;">📡 {tech}</h3>
                    </div>
                    <p><b>📏 Portata:</b> {ant['range_m']/1000:.1f} km</p>
                    <p><b>📍 Distanza:</b> {ant['distance_m']/1000:.1f} km</p>
                    <p><b>🆔 Cell ID:</b> {ant.get('cell_id', 'N/A')}</p>
                    <p><b>📶 Segnale 1km:</b> {ant.get('signal_1km', 'N/A'):.0f} dBm</p>
                </div>
            """
            
            # Marker antenna
            folium.CircleMarker(
                location=[ant['lat'], ant['lon']],
                radius=7,
                popup=folium.Popup(popup_html, max_width=350),
                color='white',
                weight=2,
                fill_color=color,
                fill_opacity=0.8
            ).add_to(m)
            
            # Cerchio di copertura (opzionale)
            if ENABLE_HEATMAP:
                folium.Circle(
                    location=[ant['lat'], ant['lon']],
                    radius=ant['range_m'],
                    color=color,
                    fill=True,
                    fill_opacity=0.1 * HEATMAP_OPACITY,
                    weight=0.5
                ).add_to(m)
        
        # Controllo layer
        folium.LayerControl(collapsed=False).add_to(m)
        
        # Salva in file temporaneo
        with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False, encoding='utf-8') as f:
            m.save(f.name)
            temp_path = f.name
        
        # Restituisci il file
        return send_file(
            temp_path,
            as_attachment=True,
            download_name=f'antenne_{center_lat}_{center_lon}_{radius_km}km.html',
            mimetype='text/html'
        )
        
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/config', methods=['GET'])
def get_config():
    """Restituisce la configurazione corrente"""
    return jsonify({
        "max_antennas": MAX_ANTENNAS,
        "default_radius_m": DEFAULT_RADIUS_M,
        "enable_heatmap": ENABLE_HEATMAP,
        "heatmap_opacity": HEATMAP_OPACITY,
        "tech_params": TECH_PARAMS
    })

# ---------------------------------------------------------
# SERVE STATIC FILES
# ---------------------------------------------------------
@app.route('/<path:path>')
def serve_static(path):
    """Serve file statici dalla cartella public"""
    return send_from_directory('public', path)

# ---------------------------------------------------------
# AVVIO
# ---------------------------------------------------------
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"🚀 Avvio Antenna Visualizer su porta {port}")
    print(f"📁 Database: {CSV_GZ_PATH}")
    print(f"🌐 Apri http://localhost:{port}")
    app.run(host='0.0.0.0', port=port, debug=True)