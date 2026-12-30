// Copyright (C) 2026 Lorenzo Boccaccia
// SPDX-License-Identifier: GPL-3.0-or-later

document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("filter-form");
    const sim = document.getElementById("simulator");
    const track = document.getElementById("track");
    const temperature = document.getElementById("temperature");
    const wetness = document.getElementById("wetness");
    const car = document.getElementById("car");
    const bucket = document.getElementById("bucket");
    const deleteBucketButton = document.getElementById("delete-bucket");
    const raceLengthInput = document.getElementById("race-length-input");
    const raceLengthUnit = document.getElementById("race-length-unit");

    const updateDeleteBucketState = () => {
        if (!deleteBucketButton) return;
        deleteBucketButton.disabled = !bucket?.value;
    };

    function updateRaceLengthInputConstraints() {
        const raceLengthInput = document.getElementById("race-length-input");
        const raceLengthUnit = document.getElementById("race-length-unit");

        if (!raceLengthInput || !raceLengthUnit) return;

        const unit = raceLengthUnit.value;

        if (unit === 'hours') {
            raceLengthInput.setAttribute('min', '0.5');
            raceLengthInput.setAttribute('step', '0.5');
        } else {
            raceLengthInput.setAttribute('min', '1');
            raceLengthInput.setAttribute('step', '0.1');
        }
    }

    function adjustRaceLength(direction) {
        const raceLengthInput = document.getElementById("race-length-input");
        const raceLengthUnit = document.getElementById("race-length-unit");

        if (!raceLengthInput || !raceLengthUnit) return;

        const currentValue = parseFloat(raceLengthInput.value) || 0;
        const unit = raceLengthUnit.value;

        if (unit === 'minutes') {
            // Special case: if current value is 1 and going up, jump to 5
            if (currentValue === 1 && direction > 0) {
                raceLengthInput.value = 5;
                return;
            }

            // Special case: if current value is <= 5 and going down, go to 1
            if (currentValue <= 5 && direction < 0) {
                raceLengthInput.value = 1;
                return;
            }

            // For other values, snap to nearest multiple of 5 then add/subtract 5
            const snapped = Math.round(currentValue / 5) * 5;
            const newValue = Math.max(1, snapped + (direction * 5));
            raceLengthInput.value = newValue;
        } else if (unit === 'hours') {
            // Adjust in 0.5 hour increments, respecting min of 0.5
            const step = 0.5;
            const newValue = Math.max(0.5, Math.round((currentValue + (direction * step)) / step) * step);
            raceLengthInput.value = newValue;
        } else if (unit === 'laps') {
            const newValue = Math.max(1, Math.round(currentValue) + direction);
            raceLengthInput.value = newValue;
        }
    }

    function deleteBucket() {
        if (!bucket?.value) return;
        if (!confirm('Delete this lap bucket from the database?')) return;

        const deleteUrl = deleteBucketButton.dataset.deleteUrl;

        const formData = new FormData();
        formData.append('bucket_id', bucket.value);
        formData.append('simulator', sim.value);
        formData.append('track', track.value);
        formData.append('temperature', temperature?.value ?? '');
        formData.append('wetness', wetness?.value ?? '');
        formData.append('car', car.value);

        fetch(deleteUrl, {
            method: 'POST',
            body: formData
        }).then(() => {
            window.location.reload();
        });
    }

    function highlightFastestStrategy() {
        // Find all total time elements
        const totalTimeElements = document.querySelectorAll('.strategy-total-time');

        if (totalTimeElements.length === 0) return;

        // Parse time strings to seconds for comparison (format: MM:SS.sss)
        const parseTimeToSeconds = (timeStr) => {
            const parts = timeStr.split(':');
            if (parts.length !== 2) return Infinity;
            const minutes = parseFloat(parts[0]);
            const seconds = parseFloat(parts[1]);
            return minutes * 60 + seconds;
        };

        // Find the fastest (minimum) time
        let fastestElement = null;
        let fastestTime = Infinity;

        totalTimeElements.forEach(element => {
            const timeStr = element.textContent.trim();
            const timeInSeconds = parseTimeToSeconds(timeStr);

            if (timeInSeconds < fastestTime) {
                fastestTime = timeInSeconds;
                fastestElement = element;
            }
        });

        // Remove fastest-time class from all elements and add to the fastest one
        totalTimeElements.forEach(element => {
            element.classList.remove('fastest-time');
        });

        if (fastestElement) {
            fastestElement.classList.add('fastest-time');
        }
    }

    const copyTelemetryButton = document.getElementById("copy-player-telemetry");
    if (copyTelemetryButton) {
        const telemetryField = document.getElementById("player-telemetry-text");
        const originalLabel = copyTelemetryButton.textContent;

        copyTelemetryButton.addEventListener("click", async () => {
            if (!telemetryField) return;
            const telemetryText = telemetryField.value || telemetryField.textContent || "";
            if (!telemetryText.trim()) return;

            let copied = false;
            if (navigator.clipboard?.writeText) {
                try {
                    await navigator.clipboard.writeText(telemetryText);
                    copied = true;
                } catch (err) {
                    copied = false;
                }
            }

            if (!copied) {
                telemetryField.value = telemetryText;
                telemetryField.select();
                telemetryField.setSelectionRange(0, telemetryField.value.length);
                copied = document.execCommand("copy");
                telemetryField.blur();
            }

            if (copied) {
                copyTelemetryButton.textContent = "Copied!";
                copyTelemetryButton.classList.add("is-copied");
                setTimeout(() => {
                    copyTelemetryButton.textContent = originalLabel;
                    copyTelemetryButton.classList.remove("is-copied");
                }, 1500);
            }
        });
    }

    function updateStrategy() {
        const raceLengthValue = document.querySelector('input[name="race_length_value"]')?.value;
        const raceLengthUnit = document.querySelector('select[name="race_length_unit"]')?.value;
        const fuelMultiplier = document.querySelector('input[name="fuel_multiplier"]')?.value;
        const tireMultiplier = document.querySelector('input[name="tire_multiplier"]')?.value;

        if (!raceLengthValue || !raceLengthUnit) {
            alert('Please enter race length and unit');
            return;
        }

        // Validate numeric input - reject NaN, empty, or invalid values
        const parsedValue = parseFloat(raceLengthValue);
        if (isNaN(parsedValue) || parsedValue <= 0) {
            alert('Please enter a valid positive number for race length');
            return;
        }

        const url = new URL(window.location.href);

        // Convert hours to minutes for backend (backend expects minutes)
        let valueToSend = raceLengthValue;
        let unitToSend = raceLengthUnit;
        if (raceLengthUnit === 'hours') {
            valueToSend = parsedValue * 60;
            unitToSend = 'minutes';
            // Preserve UI unit selection with a separate parameter
            url.searchParams.set('race_length_unit_ui', 'hours');
        } else {
            // Remove UI-only param if not using hours
            url.searchParams.delete('race_length_unit_ui');
        }

        url.searchParams.set('race_length_value', valueToSend);
        url.searchParams.set('race_length_unit', unitToSend);
        if (fuelMultiplier) url.searchParams.set('fuel_multiplier', fuelMultiplier);
        if (tireMultiplier) url.searchParams.set('tire_multiplier', tireMultiplier);

        const updateBtn = document.getElementById('update-strategy-btn');
        const originalText = updateBtn.textContent;
        updateBtn.disabled = true;
        updateBtn.textContent = 'Calculating...';

        fetch(url.toString())
            .then(response => response.text())
            .then(html => {
                const parser = new DOMParser();
                const doc = parser.parseFromString(html, 'text/html');

                // Replace all strategy panels with new ones
                const strategyContent = document.querySelector('.strategy-content');
                const newStrategyContent = doc.querySelector('.strategy-content');
                if (strategyContent && newStrategyContent) {
                    strategyContent.innerHTML = newStrategyContent.innerHTML;
                }

                // Update race config section (race meta only, not the inputs)
                const newRaceMeta = doc.querySelector('.race-meta');
                const currentRaceMeta = document.querySelector('.race-meta');
                if (newRaceMeta && currentRaceMeta) {
                    currentRaceMeta.innerHTML = newRaceMeta.innerHTML;
                } else if (newRaceMeta && !currentRaceMeta) {
                    // Insert race-meta after race-inputs if it doesn't exist
                    const raceInputs = document.querySelector('.race-inputs');
                    if (raceInputs) {
                        raceInputs.insertAdjacentHTML('afterend', newRaceMeta.outerHTML);
                    }
                }

                // Update URL without reload
                window.history.pushState({}, '', url.toString());

                // Highlight the fastest strategy after update
                highlightFastestStrategy();
            })
            .catch(error => {
                console.error('Error updating strategy:', error);
                alert('Failed to update strategy');
            })
            .finally(() => {
                const btn = document.getElementById('update-strategy-btn');
                if (btn) {
                    btn.disabled = false;
                    btn.textContent = originalText;
                }
            });
    }

    sim?.addEventListener("change", () => {
        if (track) track.value = "";
        if (temperature) temperature.value = "";
        if (wetness) wetness.value = "";
        if (car) car.value = "";
        if (bucket) bucket.value = "";
        updateDeleteBucketState();
        form.submit();
    });

    track?.addEventListener("change", () => {
        if (temperature) temperature.value = "";
        if (wetness) wetness.value = "";
        if (car) car.value = "";
        if (bucket) bucket.value = "";
        updateDeleteBucketState();
        form.submit();
    });

    temperature?.addEventListener("change", () => {
        if (car) car.value = "";
        if (bucket) bucket.value = "";
        updateDeleteBucketState();
        form.submit();
    });

    wetness?.addEventListener("change", () => {
        if (car) car.value = "";
        if (bucket) bucket.value = "";
        updateDeleteBucketState();
        form.submit();
    });

    car?.addEventListener("change", () => {
        if (bucket) bucket.value = "";
        updateDeleteBucketState();
        form.submit();
    });

    bucket?.addEventListener("change", () => {
        updateDeleteBucketState();
        form.submit();
    });

    // New event listeners replacing inline handlers
    const raceLengthDecrease = document.getElementById("race-length-decrease");
    const raceLengthIncrease = document.getElementById("race-length-increase");
    const updateStrategyBtn = document.getElementById("update-strategy-btn");

    if (raceLengthDecrease) raceLengthDecrease.addEventListener("click", () => adjustRaceLength(-1));
    if (raceLengthIncrease) raceLengthIncrease.addEventListener("click", () => adjustRaceLength(1));
    if (raceLengthUnit) raceLengthUnit.addEventListener("change", updateRaceLengthInputConstraints);
    if (updateStrategyBtn) updateStrategyBtn.addEventListener("click", updateStrategy);
    if (deleteBucketButton) deleteBucketButton.addEventListener("click", deleteBucket);

    updateDeleteBucketState();

    // Initialize race length input constraints based on current unit
    updateRaceLengthInputConstraints();

    // Restore UI unit from URL parameter if present (preserves hours selection after refresh)
    const urlParams = new URLSearchParams(window.location.search);
    const uiUnit = urlParams.get('race_length_unit_ui');
    if (uiUnit === 'hours') {
        const raceLengthUnit = document.getElementById('race-length-unit');
        const raceLengthInput = document.getElementById('race-length-input');
        if (raceLengthUnit && raceLengthInput) {
            raceLengthUnit.value = 'hours';
            // Convert backend minutes back to hours for display
            const backendValue = parseFloat(raceLengthInput.value);
            if (!isNaN(backendValue) && backendValue > 0) {
                raceLengthInput.value = (backendValue / 60).toString();
            }
            updateRaceLengthInputConstraints();
        }
    }

    // Highlight fastest strategy on page load
    highlightFastestStrategy();
});
