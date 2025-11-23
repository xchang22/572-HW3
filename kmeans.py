import math
import random
import time
import csv

try:
    from tkinter import *
except ImportError:
    Tk = None
    Canvas = None


def loadCSV(fileName):
    fileHandler = open(fileName, "rt")
    lines = fileHandler.readlines()
    fileHandler.close()
    del lines[0]  # remove the header
    dataset = []
    for line in lines:
        instance = lineToTuple(line)
        dataset.append(instance)
    return dataset


def lineToTuple(line):
    cleanLine = line.strip()
    cleanLine = cleanLine.replace('"', '')
    lineList = cleanLine.split(",")
    stringsToNumbers(lineList)
    lineTuple = tuple(lineList)
    return lineTuple


def stringsToNumbers(myList):
    for i in range(len(myList)):
        if isValidNumberString(myList[i]):
            myList[i] = float(myList[i])

def isValidNumberString(s):
    if len(s) == 0:
        return False
    if len(s) > 1 and s[0] == "-":
        s = s[1:]
    for c in s:
        if c not in "0123456789.":
            return False
    return True


######################################################################
# This section contains functions for clustering a dataset
# using the k-means algorithm.
######################################################################
CURRENT_DISTANCE = "euclidean"


def euclidean_dist(instance1, instance2):
    if instance1 is None or instance2 is None:
        return float("inf")
    sumOfSquares = 0.0
    for i in range(1, len(instance1)):
        diff = instance1[i] - instance2[i]
        sumOfSquares += diff * diff
    return sumOfSquares  # squared Euclidean distance


def cosine_dist(instance1, instance2):
    if instance1 is None or instance2 is None:
        return float("inf")
    dot = 0.0
    norm1 = 0.0
    norm2 = 0.0
    for i in range(1, len(instance1)):
        x = instance1[i]
        y = instance2[i]
        dot += x * y
        norm1 += x * x
        norm2 += y * y
    if norm1 == 0.0 or norm2 == 0.0:
        return 1.0
    cos_sim = dot / (math.sqrt(norm1) * math.sqrt(norm2))
    if cos_sim > 1.0:
        cos_sim = 1.0
    if cos_sim < -1.0:
        cos_sim = -1.0
    return 1.0 - cos_sim


def jaccard_dist(instance1, instance2):
    if instance1 is None or instance2 is None:
        return float("inf")
    minSum = 0.0
    maxSum = 0.0
    for i in range(1, len(instance1)):
        x = instance1[i]
        y = instance2[i]
        if x < y:
            minSum += x
            maxSum += y
        else:
            minSum += y
            maxSum += x
    if maxSum == 0.0:
        return 0.0
    jaccard_sim = minSum / maxSum
    return 1.0 - jaccard_sim


def distance(instance1, instance2):
    if CURRENT_DISTANCE == "euclidean":
        return euclidean_dist(instance1, instance2)
    elif CURRENT_DISTANCE == "cosine":
        return cosine_dist(instance1, instance2)
    elif CURRENT_DISTANCE == "jaccard":
        return jaccard_dist(instance1, instance2)
    else:
        return euclidean_dist(instance1, instance2)


def meanInstance(name, instanceList):
    numInstances = len(instanceList)
    if numInstances == 0:
        return
    numAttributes = len(instanceList[0])
    means = [name] + [0] * (numAttributes - 1)
    for instance in instanceList:
        for i in range(1, numAttributes):
            means[i] += instance[i]
    for i in range(1, numAttributes):
        means[i] /= float(numInstances)
    return tuple(means)


def assign(instance, centroids):
    minDistance = distance(instance, centroids[0])
    minDistanceIndex = 0
    for i in range(1, len(centroids)):
        d = distance(instance, centroids[i])
        if d < minDistance:
            minDistance = d
            minDistanceIndex = i
    return minDistanceIndex


def createEmptyListOfLists(numSubLists):
    myList = []
    for i in range(numSubLists):
        myList.append([])
    return myList


def assignAll(instances, centroids):
    clusters = createEmptyListOfLists(len(centroids))
    for instance in instances:
        clusterIndex = assign(instance, centroids)
        clusters[clusterIndex].append(instance)
    return clusters


def computeWithinss(clusters, centroids):
    result = 0.0
    for i in range(len(centroids)):
        centroid = centroids[i]
        cluster = clusters[i]
        if centroid is None:
            continue
        for instance in cluster:
            result += distance(centroid, instance)
    return result


def kmeans(instances, k, animation=False, initCentroids=None,
           stopRule="centroid", maxIters=500):
    """
    K-Means clustering with multiple stopping rules.

    stopRule:
        "centroid"     - stop when centroids do not change
        "sse_increase" - stop when SSE increases
        "max_iters"    - stop after maxIters iterations
        "combined"     - stop when any of the above is true
    """
    result = {}
    if initCentroids is None or len(initCentroids) < k:
        # randomly select k initial centroids
        random.seed(time.time())
        centroids = random.sample(instances, k)
    else:
        centroids = initCentroids

    prevCentroids = None
    prevWithinss = float("inf")
    prevClusters = None

    if animation:
        delay = 1.0  # seconds
        canvas = prepareWindow(instances)
        clusters = createEmptyListOfLists(k)
        clusters[0] = instances
        paintClusters2D(canvas, clusters, centroids, "Initial centroids")
        time.sleep(delay)

    startTime = time.time()
    iteration = 0

    while True:
        iteration += 1
        clusters = assignAll(instances, centroids)
        if animation:
            paintClusters2D(canvas, clusters, centroids, "Assign %d" % iteration)
            time.sleep(delay)

        newCentroids = computeCentroids(clusters)
        withinss = computeWithinss(clusters, newCentroids)

        if animation:
            paintClusters2D(canvas, clusters, newCentroids,
                            "Update %d, withinss %.1f" % (iteration, withinss))
            time.sleep(delay)

        stop = False

        if stopRule == "centroid":
            if prevCentroids is not None and newCentroids == prevCentroids:
                stop = True
        elif stopRule == "sse_increase":
            if withinss > prevWithinss:
                if prevClusters is not None:
                    clusters = prevClusters
                    newCentroids = prevCentroids
                    withinss = prevWithinss
                stop = True
        elif stopRule == "max_iters":
            if iteration >= maxIters:
                stop = True
        elif stopRule == "combined":
            cond1 = (prevCentroids is not None and newCentroids == prevCentroids)
            cond2 = (withinss > prevWithinss)
            cond3 = (iteration >= maxIters)
            if cond1 or cond2 or cond3:
                if cond2 and prevClusters is not None:
                    clusters = prevClusters
                    newCentroids = prevCentroids
                    withinss = prevWithinss
                stop = True
        else:
            # default to centroid-based stopping
            if prevCentroids is not None and newCentroids == prevCentroids:
                stop = True

        prevCentroids = newCentroids
        prevWithinss = withinss
        prevClusters = clusters
        centroids = newCentroids

        if stop:
            break
        if iteration >= maxIters:
            break

    endTime = time.time()

    result["clusters"] = clusters
    result["centroids"] = centroids
    result["withinss"] = withinss
    result["iterations"] = iteration
    result["runtime"] = endTime - startTime
    return result


def repeatedKMeans(instances, k, n, stopRule="centroid", maxIters=500):
    bestClustering = {}
    bestClustering["withinss"] = float("inf")
    minWithinssTrial = -1
    for i in range(1, n + 1):
        print("k-means trial %d," % i, end=" ")
        trialClustering = kmeans(instances, k, stopRule=stopRule, maxIters=maxIters)
        print("withinss: %.1f" % trialClustering["withinss"])
        if trialClustering["withinss"] < bestClustering["withinss"]:
            bestClustering = trialClustering
            minWithinssTrial = i
    print("Trial with minimum withinss:", minWithinssTrial)
    return bestClustering


######################################################################
# Visualization functions (original logic, unchanged)
######################################################################

def printTable(instances):
    for instance in instances:
        if instance is not None:
            line = instance[0] + "\t"
            for i in range(1, len(instance)):
                line += "%.2f " % instance[i]
            print(line)


def extractAttribute(instances, attributeIndex):
    result = []
    for instance in instances:
        result.append(instance[attributeIndex])
    return result


def showDataset2D(instances):
    canvas = prepareWindow(instances)
    clusters = [instances]
    paintClusters2D(canvas, clusters, [], "Dataset")


def computeCentroids(clusters):
    centroids = []
    for i in range(len(clusters)):
        name = "cluster " + str(i)
        centroids.append(meanInstance(name, clusters[i]))
    return centroids


def normalizeAttribute(attribute, minAttribute, maxAttribute):
    result = []
    if maxAttribute == minAttribute:
        return [0.5] * len(attribute)
    for i in range(len(attribute)):
        result.append((attribute[i] - minAttribute) /
                      (maxAttribute - minAttribute))
    return result


def normalizeAttributes(instances, xIndex, yIndex):
    attributeX = extractAttribute(instances, xIndex)
    attributeY = extractAttribute(instances, yIndex)
    minX = min(attributeX)
    minY = min(attributeY)
    maxX = max(attributeX)
    maxY = max(attributeY)
    normalizedAttributeX = normalizeAttribute(attributeX, minX, maxX)
    normalizedAttributeY = normalizeAttribute(attributeY, minY, maxY)
    normalizedInstances = []
    for i in range(len(instances)):
        instance = instances[i]
        normalizedInstances.append(
            (instance[0], normalizedAttributeX[i], normalizedAttributeY[i]))
    return normalizedInstances


def mergeClusters(clusters):
    result = []
    for cluster in clusters:
        result.extend(cluster)
    return result


def prepareWindow(instances):
    width = 500
    height = 500
    margin = 50
    root = Tk()
    canvas = Canvas(root, width=width, height=height, background="white")
    canvas.pack()
    canvas.data = {}
    canvas.data["margin"] = margin
    setBounds2D(canvas, instances)
    paintAxes(canvas)
    canvas.update()
    return canvas


def setBounds2D(canvas, instances):
    attributeX = extractAttribute(instances, 1)
    attributeY = extractAttribute(instances, 2)
    canvas.data["minX"] = min(attributeX)
    canvas.data["minY"] = min(attributeY)
    canvas.data["maxX"] = max(attributeX)
    canvas.data["maxY"] = max(attributeY)


def paintAxes(canvas):
    width = canvas.winfo_reqwidth()
    height = canvas.winfo_reqheight()
    margin = canvas.data["margin"]
    minX = canvas.data["minX"]
    minY = canvas.data["minY"]
    maxX = canvas.data["maxX"]
    maxY = canvas.data["maxY"]
    canvas.create_line(margin, height - margin, width - margin,
                       height - margin, arrow=LAST)
    canvas.create_line(margin, height - margin, margin, margin, arrow=LAST)
    canvas.create_text(width - margin, height - margin + 10,
                       text=str(maxX), anchor="n")
    canvas.create_text(margin - 10, margin, text=str(maxY), anchor="e")
    canvas.create_text(margin, height - margin + 10,
                       text=str(minX), anchor="n")
    canvas.create_text(margin - 10, height - margin,
                       text=str(minY), anchor="e")


def mapPointToCanvas(canvas, instance):
    width = canvas.winfo_reqwidth()
    height = canvas.winfo_reqheight()
    margin = canvas.data["margin"]
    minX = canvas.data["minX"]
    minY = canvas.data["minY"]
    maxX = canvas.data["maxX"]
    maxY = canvas.data["maxY"]
    x = instance[1]
    y = instance[2]
    if maxX == minX:
        mappedX = width / 2
    else:
        mappedX = margin + (width - 2 * margin) * (x - minX) / (maxX - minX)
    if maxY == minY:
        mappedY = height / 2
    else:
        mappedY = height - margin - \
            (height - 2 * margin) * (y - minY) / (maxY - minY)
    mappedPoint = (mappedX, mappedY)
    return mappedPoint


def drawPoints(canvas, instances, color, shape):
    radius = 3
    for instance in instances:
        (x, y) = mapPointToCanvas(canvas, instance)
        if shape == "circle":
            canvas.create_oval(x - radius, y - radius,
                               x + radius, y + radius,
                               fill=color, outline="")
        elif shape == "square":
            canvas.create_rectangle(x - radius, y - radius,
                                    x + radius, y + radius,
                                    fill=color, outline="")
    canvas.update()


def connectPoints(canvas, instances1, instances2, color):
    for instance1 in instances1:
        (x1, y1) = mapPointToCanvas(canvas, instance1)
        for instance2 in instances2:
            (x2, y2) = mapPointToCanvas(canvas, instance2)
            canvas.create_line(x1, y1, x2, y2, fill=color)
    canvas.update()


def paintClusters2D(canvas, clusters, centroids, title):
    canvas.delete("all")
    paintAxes(canvas)
    colors = ["red", "green", "blue", "orange", "magenta",
              "cyan", "brown", "gray", "purple", "black"]
    for i in range(len(clusters)):
        instances = clusters[i]
        if len(instances) > 0:
            color = colors[i % len(colors)]
            drawPoints(canvas, instances, color, "circle")
            centroid = centroids[i]
            if centroid is not None:
                drawPoints(canvas, [centroid], color, "square")
                connectPoints(canvas, [centroid], instances, color)
    width = canvas.winfo_reqwidth()
    canvas.create_text(width / 2, 20, text=title, font="Sans 14")
    canvas.update()

def loadDataAndLabels(dataFileName, labelFileName):
    """
    Read data.csv and label.csv and return:
      instances: list of (id, f1, f2, ..., f784)
      labels   : list of integers
    """
    instances = []
    labels = []
    with open(dataFileName, "r") as df, open(labelFileName, "r") as lf:
        data_reader = csv.reader(df)
        label_reader = csv.reader(lf)
        idx = 0
        for d_row, l_row in zip(data_reader, label_reader):
            if not d_row:
                continue
            features = []
            for v in d_row:
                v = v.strip()
                if v == "":
                    features.append(0.0)
                else:
                    features.append(float(v))
            instance = [str(idx)]
            instance.extend(features)
            instances.append(tuple(instance))
            labels.append(int(l_row[0]))
            idx += 1
    return instances, labels


def getClusterAssignments(clusters, numInstances):
    """
    Return a list clusterIndexOf[i] giving the cluster index of sample i.
    Assumes instance[0] is a string id that can be cast to int.
    """
    clusterIndexOf = [0] * numInstances
    for c_idx, cluster in enumerate(clusters):
        for inst in cluster:
            idx = int(inst[0])
            clusterIndexOf[idx] = c_idx
    return clusterIndexOf


def computeClusterAccuracy(clusters, labels, numClasses):
    """
    Majority-vote labeling for each cluster, then compute global accuracy.
    """
    numInstances = len(labels)
    clusterIndexOf = getClusterAssignments(clusters, numInstances)

    votes = [[0] * numClasses for _ in range(len(clusters))]
    for i in range(numInstances):
        c = clusterIndexOf[i]
        y = labels[i]
        votes[c][y] += 1

    clusterToLabel = {}
    for c in range(len(clusters)):
        bestLabel = 0
        bestCount = -1
        for lab in range(numClasses):
            if votes[c][lab] > bestCount:
                bestCount = votes[c][lab]
                bestLabel = lab
        clusterToLabel[c] = bestLabel

    correct = 0
    for i in range(numInstances):
        c = clusterIndexOf[i]
        pred = clusterToLabel[c]
        if pred == labels[i]:
            correct += 1

    return float(correct) / numInstances


def runKMeansOnce(instances, k, distanceName,
                  stopRule="centroid", maxIters=500):
    global CURRENT_DISTANCE
    CURRENT_DISTANCE = distanceName
    result = kmeans(instances, k,
                    animation=False,
                    initCentroids=None,
                    stopRule=stopRule,
                    maxIters=maxIters)
    print(
        "  distance = %-9s | stop_rule = %-10s | SSE = %.2f | iters = %3d | time = %.3fs"
        % (distanceName, stopRule, result["withinss"],
           result["iterations"], result["runtime"])
    )
    return result


######################################################################
# Main: runs Q1–Q4 experiments
######################################################################

def main():
    instances, labels = loadDataAndLabels("data.csv", "label.csv")
    numClasses = len(set(labels))
    k = numClasses

    print("Loaded %d instances, %d labels" % (len(instances), len(labels)))
    print("Number of classes =", numClasses, " -> K =", k)

    # Q1: SSE comparison for three distances
    print("\nQ1: SSE for Euclidean / Cosine / Jaccard (centroid stop rule, maxIters=500)")

    res_eu = runKMeansOnce(instances, k, "euclidean",
                           stopRule="centroid", maxIters=500)
    res_co = runKMeansOnce(instances, k, "cosine",
                           stopRule="centroid", maxIters=500)
    res_ja = runKMeansOnce(instances, k, "jaccard",
                           stopRule="centroid", maxIters=500)

    print("\nQ1 summary (SSE):")
    print("  Euclidean: %.2f" % res_eu["withinss"])
    print("  Cosine   : %.2f" % res_co["withinss"])
    print("  Jaccard  : %.2f" % res_ja["withinss"])

    # Q2: clustering accuracy
    print("\nQ2: clustering accuracy (majority vote)")
    acc_eu = computeClusterAccuracy(res_eu["clusters"], labels, numClasses)
    acc_co = computeClusterAccuracy(res_co["clusters"], labels, numClasses)
    acc_ja = computeClusterAccuracy(res_ja["clusters"], labels, numClasses)
    print("  Accuracy:")
    print("    Euclidean: %.4f" % acc_eu)
    print("    Cosine   : %.4f" % acc_co)
    print("    Jaccard  : %.4f" % acc_ja)

    # Q3: combined stop rule
    print("\nQ3: combined stop rule (centroid or SSE increase or maxIters=500)")
    runKMeansOnce(instances, k, "euclidean",
                  stopRule="combined", maxIters=500)
    runKMeansOnce(instances, k, "cosine",
                  stopRule="combined", maxIters=500)
    runKMeansOnce(instances, k, "jaccard",
                  stopRule="combined", maxIters=500)

    # Q4: different single stop rules
    print("\nQ4: single stop rules (centroid / sse_increase / max_iters, maxIters=500)")
    stopRules = ["centroid", "sse_increase", "max_iters"]
    for rule in stopRules:
        print("\n  stop_rule =", rule)
        for dist in ["euclidean", "cosine", "jaccard"]:
            runKMeansOnce(instances, k, dist,
                          stopRule=rule, maxIters=500)


if __name__ == "__main__":
    main()
