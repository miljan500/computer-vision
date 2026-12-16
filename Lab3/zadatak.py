import numpy as np
import cv2 as cv


def combineImages(img1, img2):

    gray1 = cv.cvtColor(img1, cv.COLOR_BGR2GRAY)
    gray2 = cv.cvtColor(img2, cv.COLOR_BGR2GRAY)

    detector = cv.SIFT_create()
    kp1, des1 = detector.detectAndCompute(gray1, None)
    kp2, des2 = detector.detectAndCompute(gray2, None)

    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    matcher = cv.FlannBasedMatcher(index_params, search_params)
    matches = matcher.knnMatch(des1, des2, k=2)

    good = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good.append(m)

    if len(good) > 30:

        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        M, _ = cv.findHomography(src_pts, dst_pts, cv.RANSAC, 5.0)
    else:
        print("Nema dovoljno pronadjenih parova, upareno: {}/{}".format(len(good), 30))
        return None

    NewFrameSize, Correction, HomographyMatrix = GetNewFrameSizeAndMatrix(M, img1.shape[:2], img2.shape[:2])

    combinedImage = cv.warpPerspective(img1, HomographyMatrix, (NewFrameSize[1], NewFrameSize[0]))
    combinedImage[Correction[1]:Correction[1] + img2.shape[0], Correction[0]:Correction[0] + img2.shape[1]] = img2
    return combinedImage


def GetNewFrameSizeAndMatrix(HomographyMatrix, Sec_ImageShape, Base_ImageShape):
    (Height, Width) = Sec_ImageShape

    InitialMatrix = np.array([[0, Width - 1, Width - 1, 0],
                              [0, 0, Height - 1, Height - 1],
                              [1, 1, 1, 1]])

    FinalMatrix = np.dot(HomographyMatrix, InitialMatrix)
    [x, y, c] = FinalMatrix

    x = np.divide(x, c)
    y = np.divide(y, c)

    min_x, max_x = int(round(min(x))), int(round(max(x)))
    min_y, max_y = int(round(min(y))), int(round(max(y)))

    New_Width = max_x
    New_Height = max_y
    Correction = [0, 0]
    if min_x < 0:
        New_Width -= min_x
        Correction[0] = abs(min_x)
    if min_y < 0:
        New_Height -= min_y
        Correction[1] = abs(min_y)

    if New_Width < Base_ImageShape[1] + Correction[0]:
        New_Width = Base_ImageShape[1] + Correction[0]
    if New_Height < Base_ImageShape[0] + Correction[1]:
        New_Height = Base_ImageShape[0] + Correction[1]

    x = np.add(x, Correction[0])
    y = np.add(y, Correction[1])
    OldInitialPoints = np.float32([[0, 0],
                                   [Width - 1, 0],
                                   [Width - 1, Height - 1],
                                   [0, Height - 1]])
    NewFinalPonts = np.float32(np.array([x, y]).transpose())

    HomographyMatrix = cv.getPerspectiveTransform(OldInitialPoints, NewFinalPonts)

    return [New_Height, New_Width], Correction, HomographyMatrix


if __name__ == "__main__":
    img1 = cv.imread('Slike Ulazne/1.jpg')
    img2 = cv.imread('Slike Ulazne/2.jpg')
    img3 = cv.imread('Slike Ulazne/3.jpg')

    combinedImage = combineImages(img3, img2)
    if combinedImage is not None:
        combinedImage = combineImages(img1, combinedImage)

    if combinedImage is not None:
        cv.imshow('Panorama', combinedImage)
        cv.imwrite("output.jpg", combinedImage)
        cv.waitKey(0)