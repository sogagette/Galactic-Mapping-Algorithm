#%%
import os
import numpy as np
from matplotlib import pyplot as plt
import pandas as pd
from scipy.ndimage import gaussian_filter1d

# CONSTANTS FOR GALAXY ROTATION CURVE
# Distance of the sun to the galactic center
R0 = 8000
# Sun's velocity around the galactic center
V0 = 230

# CONSTANTS FOR DATA
# Which galactic longitude to start working on (degrees)
startAngle = 5
# Which galactic longitude to stop working after
endAngle = 235
# Increment in galactic longitude between every measure
incrementAngle = 5
# What row/line to start reading valid CSV data from
startRow = 9

# ALGORITHM PARAMETERS
# ogSpikeSens: How sensitive the algorithm is for suspected clouds when interating through data. Look for a good balance that minimizes noise while not omitting too many valid clouds.
spikeSensitivity = 4
# intensityThreshold: How much intensity is required to catalog a cloud. Intensity is normalized so this value falls between 0 and 1.
intensityThreshold = 0.3
# How much data will be smoothed during analysis.
# Far: For clouds in quadrants I and IV. This should be low, as signals here are already weaker.
# Near: For clouds in quadrants II and III. Should generally be higher than the far value.
smoothSigmaFar= 0.64
smoothSigmaNear = 1.5
# How wide the peak must be in order to catalog a cloud.
# Far: For clouds in quadrants I and IV.
# Near: For clouds in quadrants II and III.
peakWidthThresholdFar = 5
peakWidthThresholdNear = 5
# Export plot
exportPlot = False
exportName = "myPlot"

# Function that handles the trigonometry for calculating cloud coordinates.
def processCoords(currentAngle, data, i, R):
    isFar = (currentAngle <= 90 or currentAngle >= 270) # True if we are observing in quandrant I or quadrant IV
    
    discriminant = R**2 - (R0**2 * np.sin(np.deg2rad(currentAngle))**2)
    roots = sqrtRoots(discriminant)

    if roots is None: # In case of complex roots, discard unphysical result
        i += 1
        return None

    r = roots + (R0 * np.cos(np.deg2rad(currentAngle)))

    intensity = data.iloc[i, 1] / max(data.iloc[:, 1])

    if isFar:
        nearer = checkDec(currentAngle, i, data.iloc[i, 1])

    # Check if cloud is further away or closer if ambiguous answer exists
    if isFar and nearer and r[1] > 0:
        r = r[1]
    elif isFar and not nearer and r[0] > 0:
        r = r[0]
    elif not isFar and r[0] > 0:
        r = r[0]
    elif not isFar and r[1] > 0:
        r = r[1]
    else:
        intensity = 0

    # Convert to cartesian coordinates
    x = r * np.cos(np.deg2rad(currentAngle)-np.deg2rad(90))
    y = r * np.sin(np.deg2rad(currentAngle)-np.deg2rad(90)) + R0

    return x, y, intensity

# Function that returns the two roots of a number n.
def sqrtRoots(n):
    if n < 0: # Discard unphysical result -- in the case of complex roots
        return None
    sq = np.sqrt(n)
    return np.array([-sq, sq])

# (Only relevant to data gathered in longitutdes between 270 - 0 degrees and 0 - 90 degrees (quadrant I and IV))
# Checks the given gas cloud  on a slight declination (positive and negative) to determine if the given cloud's position is closer or further away in case of ambiguous result.
# If a slight declination change leads to a large decrease in intensity, the cloud is likely further away.
def checkDec(currentAngle, vIndex, I):
    dataDecPos = pd.read_csv(f'../DATA/ONDECPOS/{currentAngle}.txt', delimiter=' ', skiprows=startRow - 1)
    dataDecNeg = pd.read_csv(f'../DATA/ONDECNEG/{currentAngle}.txt', delimiter=' ', skiprows=startRow - 1)

    if (I - dataDecPos.iloc[vIndex, 1]) < 40 or (I - dataDecNeg.iloc[vIndex, 1]) < 40:
        # The gas cloud is "close"
        return True
    else:
        # The gas cloud is further away
        return False

# Main function of the program.
# Given a startAngle, it will read CSV/text files with names corresponding to the angles from startAngle to endAngle incremented by incrementAngle and
# returns an array containing the clouds detected.
def extractPos(startAngle, endLongitude, incrementLongitude):
    clouds = []

    # Set the current angle to the invariable startAngle
    currentLongitude = startAngle

    # Iterates through all data files (longitude)
    while currentLongitude <= endLongitude:
        data = pd.read_csv(f'../DATA/{currentLongitude}.txt', delimiter=' ', skiprows=startRow-1) # Read CSV file for current longitude
        smoothed = gaussian_filter1d(data.iloc[:, 1], sigma = smoothSigmaFar if currentLongitude <= 90 or currentLongitude >= 270 else smoothSigmaNear) # Produce smoothed version of above CSV (useful for eliminating noise)

        i = 0
        numLines = len(smoothed)

        lastMaxVelocity = None # Will hold the relative velocity of the latest nebula detected at a local maximum in the data
        while i < numLines - 1: # Begin iterating through rows/lines in the data
            if (smoothed[i+1] - smoothed[i]) > spikeSensitivity: # True when a spike is detected
                if lastMaxVelocity != None: # If a lastMaxVelocity exists and a climb is beginning, we know that the current datapoint represents an extreme point (local minimum), which may also represent a cloud.
                    minVelocity = data.iloc[i, 0] # Holds the velocity corresponding to this local minimum

                    # Begin trigonometric calculations
                    R = (R0 * V0 * np.sin(np.deg2rad(currentLongitude)))/(V0 * np.sin(np.deg2rad(currentLongitude)) + minVelocity)

                    trigResult = processCoords(currentLongitude, data, i, R)
                    if trigResult == None:
                        i += 1
                        continue
                    else:
                        x, y, intensity = trigResult

                    # Ensure this suspected cloud is not just noise
                    if intensity > intensityThreshold:
                        clouds.append([x, y, intensity])
                    minVelocity = None

                # Begin "climbing" the detected spike in intensity with the goal of finding its highest point
                maxVelocity = 0
                j = i
                while (smoothed[j + 1] - smoothed[j]) > 0: # Climb until highest point is found
                    j += 1
                    if (j + 1) > numLines:
                        break # Reached end of data
                    maxVelocity = data.iloc[j, 0] 

                minPeakWidth = peakWidthThresholdFar if (currentLongitude <= 90 or currentLongitude >= 270) else peakWidthThresholdNear # Ensure spike was wide enough/climb was long enough to register as a cloud
                peak_width = j - i
                if peak_width < minPeakWidth:
                    i = j + 1
                    continue  

                # Begin trigonometric calculations
                R = (R0 * V0 * np.sin(np.deg2rad(currentLongitude)))/(V0 * np.sin(np.deg2rad(currentLongitude)) + maxVelocity)

                trigResult = processCoords(currentLongitude, data, j, R)
                if trigResult == None:
                    i = j + 1
                    continue
                else:
                    x, y, intensity = trigResult
                
                # Ensure this suspected cloud is not just noise
                if intensity > intensityThreshold:
                    clouds.append([x, y, intensity])
                    lastMaxVelocity = maxVelocity
                i = (j + 1)
            i += 1

        currentLongitude += incrementLongitude
    return clouds

# Run main function
clouds = extractPos(startAngle, endAngle, incrementAngle)


# Plot clouds on the galactic plane
print(f"Amount of clouds: {len(clouds)}")
for cloud in clouds:
    x, y, intensity = cloud
    plt.scatter(x, y, c = "r", s = intensity * 5 )

# Add galactic center to plot
plt.scatter(0, 0, s = 100, marker = "P", c = "y")
plt.scatter(0, 0, s = 40, c = "k")

# Add earth to plot
plt.scatter(0, 8000, marker = "1", s = 100, c = "k")
plt.scatter(0, 8000, marker = "1", s = 80, c = "k")

# Add galactic longitudes to plot
plt.text(0, -15000, "0°", c = "k")
plt.text(-1000, 15000, "180°", c = "k")
plt.text(14000, 0, "90°", c = "k")
plt.text(-16000, 0, "270°", c = "k")

# Set dimensions of plot
plt.scatter(15000, 15000, s = 1, c = "w", alpha=0)
plt.scatter(-15000, -15000, s = 1, c = "w", alpha=0)

# Optional plot styling
plt.gca().set_aspect('equal')
plt.box(False)
plt.tick_params(left=False, bottom=False, labelbottom=False, labelleft=False)

# Export plot as .png
i = 0
while exportPlot:
    i += 1
    newName = f'../EXPORT/{exportName}{i}.png'
    if os.path.exists(newName):
        continue
    plt.savefig(newName)
    break