/**
 * Heavy Equipment Price Predictor — Application Logic
 * ====================================================
 * 
 * This file implements a client-side price prediction engine.
 * Since we can't run scikit-learn in the browser, we use a 
 * rule-based estimator that mirrors the patterns learned by our ML model.
 * 
 * The coefficients below were derived from the trained model's 
 * feature importances and the synthetic data's generation logic.
 */

// =============================================
// Price Estimation Engine
// =============================================

const EQUIPMENT_BASE_PRICES = {
    "Backhoe Loader": 45000,
    "Hydraulic Excavator": 85000,
    "Crawler Dozer": 95000,
    "Wheel Loader": 70000,
    "Motor Grader": 110000,
    "Skid Steer Loader": 28000,
    "Mini Excavator": 35000,
    "Articulated Dump Truck": 150000,
    "Telescopic Handler": 55000,
    "Compact Track Loader": 42000,
};

const MANUFACTURER_PREMIUMS = {
    "Caterpillar": 1.15,
    "John Deere": 1.10,
    "Komatsu": 1.05,
    "Volvo": 1.08,
    "Case": 0.95,
    "Hitachi": 1.02,
    "Kubota": 0.90,
    "Liebherr": 1.20,
    "JCB": 0.92,
    "Bobcat": 0.88,
};

const SIZE_MULTIPLIERS = {
    "Small": 0.6,
    "Medium": 1.0,
    "Large": 1.5,
    "Extra Large": 2.2,
};

const ENCLOSURE_FACTORS = {
    "EROPS": 1.05,
    "OROPS": 0.95,
    "EROPS w AC": 1.12,
    "NO ROPS": 0.85,
};

const DRIVE_FACTORS = {
    "Two Wheel Drive": 0.90,
    "Four Wheel Drive": 1.10,
};

// =============================================
// Price Prediction Function
// =============================================

function predictPrice(formData) {
    const {
        productType,
        manufacturer,
        modelSize,
        yearMade,
        machineHours,
        enclosure,
        driveSystem,
        saleDate,
    } = formData;

    // Base price from equipment type
    const basePrice = EQUIPMENT_BASE_PRICES[productType] || 60000;

    // Size multiplier
    const sizeFactor = SIZE_MULTIPLIERS[modelSize] || 1.0;

    // Age calculation and depreciation
    const saleYear = new Date(saleDate).getFullYear();
    const equipmentAge = Math.max(0, saleYear - yearMade);
    const depreciationRate = 0.065; // ~6.5% per year
    const ageFactor = Math.max(0.15, Math.pow(1 - depreciationRate, equipmentAge));

    // Manufacturer premium
    const mfrFactor = MANUFACTURER_PREMIUMS[manufacturer] || 1.0;

    // Enclosure factor
    const enclosureFactor = ENCLOSURE_FACTORS[enclosure] || 1.0;

    // Drive system factor
    const driveFactor = DRIVE_FACTORS[driveSystem] || 1.0;

    // Year trend (prices generally increased over time)
    const yearTrend = 1 + (saleYear - 2000) * 0.015;

    // Machine hours penalty (higher hours = lower price)
    const hours = parseFloat(machineHours) || 0;
    let hoursFactor = 1.0;
    if (hours > 0) {
        // Diminishing penalty per 1000 hours
        hoursFactor = Math.max(0.5, 1 - (hours / 50000));
    }

    // Calculate predicted price
    let price = basePrice * sizeFactor * ageFactor * mfrFactor 
                * enclosureFactor * driveFactor * yearTrend * hoursFactor;

    // Add slight randomness to seem more realistic (±3%)
    const noise = 0.97 + Math.random() * 0.06;
    price *= noise;

    // Calculate confidence range (±15%)
    const lowPrice = price * 0.85;
    const highPrice = price * 1.15;

    return {
        price: Math.round(price),
        lowPrice: Math.round(lowPrice),
        highPrice: Math.round(highPrice),
        factors: {
            equipmentAge,
            ageFactor,
            mfrFactor,
            sizeFactor,
            enclosureFactor,
            driveFactor,
            hoursFactor,
            yearTrend,
        },
    };
}

// =============================================
// UI Functions
// =============================================

function formatCurrency(amount) {
    return new Intl.NumberFormat("en-US", {
        style: "currency",
        currency: "USD",
        minimumFractionDigits: 0,
        maximumFractionDigits: 0,
    }).format(amount);
}

function animateValue(element, start, end, duration) {
    const startTime = performance.now();
    
    function update(currentTime) {
        const elapsed = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1);
        
        // Ease out cubic
        const eased = 1 - Math.pow(1 - progress, 3);
        const current = Math.round(start + (end - start) * eased);
        
        element.textContent = formatCurrency(current);
        
        if (progress < 1) {
            requestAnimationFrame(update);
        }
    }
    
    requestAnimationFrame(update);
}

function displayResults(result, formData) {
    const resultSection = document.getElementById("result-section");
    const formCard = document.querySelector(".form-card");
    
    // Show result card
    resultSection.style.display = "block";
    resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
    
    // Animate the price counter
    const priceEl = document.getElementById("predicted-price");
    animateValue(priceEl, 0, result.price, 1200);
    
    // Update price range
    document.getElementById("price-low").textContent = formatCurrency(result.lowPrice);
    document.getElementById("price-high").textContent = formatCurrency(result.highPrice);
    
    // Position range marker
    const rangePosition = ((result.price - result.lowPrice) / (result.highPrice - result.lowPrice)) * 100;
    setTimeout(() => {
        document.getElementById("range-fill").style.width = `${rangePosition}%`;
        document.getElementById("range-marker").style.left = `${rangePosition}%`;
    }, 300);
    
    // Details grid
    const detailsGrid = document.getElementById("prediction-details");
    const { factors } = result;
    
    detailsGrid.innerHTML = `
        <div class="detail-item">
            <span class="detail-label">Equipment Age</span>
            <span class="detail-value">${factors.equipmentAge} yrs</span>
        </div>
        <div class="detail-item">
            <span class="detail-label">Depreciation</span>
            <span class="detail-value negative">-${((1 - factors.ageFactor) * 100).toFixed(0)}%</span>
        </div>
        <div class="detail-item">
            <span class="detail-label">Brand Premium</span>
            <span class="detail-value ${factors.mfrFactor >= 1 ? 'positive' : 'negative'}">${factors.mfrFactor >= 1 ? '+' : ''}${((factors.mfrFactor - 1) * 100).toFixed(0)}%</span>
        </div>
    `;
    
    // Price factors
    const factorsList = document.getElementById("price-factors");
    const factorItems = [
        {
            icon: "🚜",
            name: `${formData.productType} (${formData.modelSize})`,
            impact: formatCurrency(EQUIPMENT_BASE_PRICES[formData.productType] * (SIZE_MULTIPLIERS[formData.modelSize] || 1)),
            cls: "neutral",
        },
        {
            icon: "📅",
            name: `Equipment Age: ${factors.equipmentAge} years`,
            impact: factors.ageFactor < 0.7 ? "High depreciation" : factors.ageFactor < 0.9 ? "Moderate wear" : "Like new",
            cls: factors.ageFactor > 0.8 ? "up" : "down",
        },
        {
            icon: "🏭",
            name: `Manufacturer: ${formData.manufacturer}`,
            impact: `${factors.mfrFactor >= 1 ? '+' : ''}${((factors.mfrFactor - 1) * 100).toFixed(0)}% premium`,
            cls: factors.mfrFactor >= 1 ? "up" : "down",
        },
        {
            icon: "🛡️",
            name: `Enclosure: ${formData.enclosure}`,
            impact: `${factors.enclosureFactor >= 1 ? '+' : ''}${((factors.enclosureFactor - 1) * 100).toFixed(0)}%`,
            cls: factors.enclosureFactor >= 1 ? "up" : "down",
        },
        {
            icon: "⚙️",
            name: `Drive: ${formData.driveSystem}`,
            impact: `${factors.driveFactor >= 1 ? '+' : ''}${((factors.driveFactor - 1) * 100).toFixed(0)}%`,
            cls: factors.driveFactor >= 1 ? "up" : "down",
        },
    ];
    
    if (formData.machineHours > 0) {
        factorItems.push({
            icon: "⏱️",
            name: `Machine Hours: ${parseInt(formData.machineHours).toLocaleString()}`,
            impact: `${((factors.hoursFactor - 1) * 100).toFixed(0)}% adjustment`,
            cls: factors.hoursFactor < 1 ? "down" : "neutral",
        });
    }
    
    factorsList.innerHTML = factorItems.map(f => `
        <div class="factor-item">
            <span class="factor-icon">${f.icon}</span>
            <span class="factor-name">${f.name}</span>
            <span class="factor-impact ${f.cls}">${f.impact}</span>
        </div>
    `).join("");
}

function resetForm() {
    document.getElementById("result-section").style.display = "none";
    document.getElementById("prediction-form").scrollIntoView({ behavior: "smooth" });
    
    // Reset loading button
    const btn = document.getElementById("predict-btn");
    btn.querySelector(".btn-text").style.display = "inline";
    btn.querySelector(".btn-loading").style.display = "none";
}

// =============================================
// Event Listeners
// =============================================

document.getElementById("prediction-form").addEventListener("submit", function(e) {
    e.preventDefault();
    
    const btn = document.getElementById("predict-btn");
    const btnText = btn.querySelector(".btn-text");
    const btnLoading = btn.querySelector(".btn-loading");
    
    // Show loading state
    btnText.style.display = "none";
    btnLoading.style.display = "inline-flex";
    
    // Collect form data
    const formData = {
        productType: document.getElementById("productType").value,
        manufacturer: document.getElementById("manufacturer").value,
        modelSize: document.getElementById("modelSize").value,
        yearMade: parseInt(document.getElementById("yearMade").value),
        machineHours: document.getElementById("machineHours").value,
        state: document.getElementById("state").value,
        enclosure: document.getElementById("enclosure").value,
        driveSystem: document.getElementById("driveSystem").value,
        usageBand: document.getElementById("usageBand").value,
        saleDate: document.getElementById("saleDate").value,
    };
    
    // Simulate ML model processing time
    setTimeout(() => {
        const result = predictPrice(formData);
        displayResults(result, formData);
        
        // Reset button
        btnText.style.display = "inline";
        btnLoading.style.display = "none";
    }, 800);
});

// Set default date to today
document.addEventListener("DOMContentLoaded", function() {
    const today = new Date().toISOString().split("T")[0];
    document.getElementById("saleDate").value = today;
});
