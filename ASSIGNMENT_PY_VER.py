import cv2 # عشان نقرأ الصورة ونحولها الى ابيض واسود 
import numpy as np # عشان نسوي padding للصورة
import matplotlib.pyplot as plt # عشان نعرض الصور جنب بعض
#read img as gratscale
img = cv2.imread("image2.jpg", cv2.IMREAD_GRAYSCALE)
img_copy = img.copy() # to preserve the original image for later use
img = img/255.0 
# create black image with the same size as the original image
x,y = img.shape
noisy_img = np.zeros((x,y), dtype=np.float32)
# نضيف الضوضاء salt & pepper للصورة 
# عشان توضح لنا نتيجة الفلاتر اكثر

pepper = 0.05 # نسبة البكسلات السوداء
salt = 1 - pepper # نسبة البكسلات البيضاء
for i in range(x):
    for j in range(y):
        random = np.random.rand() # random number between 0 and 1
        if random < pepper:
            noisy_img[i,j] = 0 # pepper
        elif random > salt:
            noisy_img[i,j] = 1 # salt
        else:
            noisy_img[i,j] = img[i,j] # original pixel value
# cv2.imshow("Grayscale Image", img)
# cv2.waitKey(0)
# cv2.imshow("image with salt and pepper noise", noisy_img)
# cv2.waitKey(0)
plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')
plt.axis('off')
plt.subplot(1,2,2)
plt.imshow(noisy_img, cmap='gray')
plt.title('Image with Salt & Pepper Noise')
plt.axis('off')
plt.tight_layout()
plt.show()

# adding white gaussian noise to the image
gauss_noise = np.zeros((x,y), dtype=np.uint8)
mean = 0
std = 100
gauss_noise = (cv2.randn(gauss_noise, mean, std)).astype(np.uint8) # generate gaussian noise with mean 0 and std 100
gauss_noisy_img = cv2.add(img_copy, gauss_noise) 
plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')
plt.axis('off')
plt.subplot(1,2,2)
plt.imshow(gauss_noisy_img, cmap='gray')
plt.title('Image with Gaussian Noise')
plt.axis('off')
plt.tight_layout()
plt.show()
#Apply padding to the image 
#to prevent the image size from getting reduced after applying the filter 
# (when multiplying 6*6 image with 3*3 filter the output will be 4*4)
# when this happes we lose a lot of information from the image
# also the corner pixels of the image without padding does not get enough attention copared to the other pixels
# padding means give a border to an image with some values (zero, edge, reflect, etc)
fitler_size = 5
pad_size = fitler_size // 2 # 5 // 2 = 2 so we will add 2 pixels to each side of the image

# ((pad_size,pad_size),(pad_size,pad_size)) define the amount of pixels to each side
# the first tuple is for rows (top, bottom), and the second is for columns (left, right)
# mode='edge' means the padding pixels are filled with the value of the nearest edge pixel of the actual image. 
padded_img = np.pad(noisy_img, ((pad_size,pad_size),(pad_size,pad_size)), mode="edge") 
gauss_noisy_img_padded = np.pad(gauss_noisy_img, ((pad_size,pad_size),(pad_size,pad_size)), mode="edge")
# cv2.imshow("Padded Image", padded_img)
# cv2.waitKey(0)
print("Original shape:", noisy_img.shape)
# the padded image will have a shape of (original height + 2*pad_size, original width + 2*pad_size)
print("Padded shape:", padded_img.shape)

# Show original and padded images side by side for comparison
plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.imshow(noisy_img, cmap='gray')
plt.title('Original Image')
plt.axis('off')
plt.subplot(1,2,2)
plt.imshow(padded_img, cmap='gray')
plt.title('Padded Image')
plt.axis('off')
plt.tight_layout()
plt.show()
#Part A image filtering in the spatial domain
# Now we will apply the mean filter to the padded image
def filter(noisy_img, padded_img, fitler_size, filter_type):
    temp_img_without_padding = np.zeros_like(noisy_img) # to precerve the original image size 
    # because we want to produce the output image with the same size as the original image
    for i in range(noisy_img.shape[0]): # loop through the rows of the original image (not the padded one)
        for j in range(noisy_img.shape[1]): # loop through the cols
            # we will take the 5*5 region from the padded image that corresponds to the current pixel in the original image
            region = padded_img[i:i+fitler_size, j:j+fitler_size]
            # this will give us a 5*5 region around the current pixel (i,j) in the original image
            
            if filter_type == "mean":
                temp_img_without_padding[i,j] = np.mean(region) # we will calculate the mean of this region and assign it to the corresponding pixel in the output image
            elif filter_type == "median":
                temp_img_without_padding[i,j] = np.median(region)
    return temp_img_without_padding


mean_filtered_img = filter(noisy_img, padded_img, fitler_size, "mean")
median_filtered_img = filter(noisy_img, padded_img, fitler_size, "median")
# Show original, mean filtered, and median filtered images side by side for comparison
plt.figure(figsize=(15,5))
plt.subplot(1,3,1)
plt.imshow(noisy_img, cmap='gray')
plt.title('Original Image')
plt.axis('off')
plt.subplot(1,3,2)
plt.imshow(mean_filtered_img, cmap='gray')
plt.title('Mean Filtered Image')
plt.axis('off')
plt.subplot(1,3,3)
plt.imshow(median_filtered_img, cmap='gray')
plt.title('Median Filtered Image')
plt.axis('off')
plt.tight_layout()
plt.show()

mean_filtered_img_gauss = filter(gauss_noisy_img, gauss_noisy_img_padded, fitler_size, "mean")
median_filtered_img_gauss = filter(gauss_noisy_img, gauss_noisy_img_padded, fitler_size, "median")
plt.figure(figsize=(15,5))
plt.subplot(1,3,1)
plt.imshow(gauss_noisy_img, cmap='gray')
plt.title('Original Image with Gaussian Noise')
plt.axis('off')
plt.subplot(1,3,2)
plt.imshow(mean_filtered_img_gauss, cmap='gray')
plt.title('Mean Filtered Image with Gaussian Noise')
plt.axis('off')
plt.subplot(1,3,3)
plt.imshow(median_filtered_img_gauss, cmap='gray')
plt.title('Median Filtered Image with Gaussian Noise')
plt.axis('off')
plt.tight_layout()
plt.show()


#Part B image filtering in the frequency domain
# from chapter 3 in the lecture notes slide 85
Freq_img = np.fft.fft2(noisy_img) # convert image and filter to fourier domain

plt.figure(figsize=(10,5))
plt.subplot(1,3,1)
plt.imshow(noisy_img, cmap='gray')
plt.title('Original noisy Image')
plt.axis('off')

plt.subplot(1,3,2)
plt.imshow(np.log(np.abs(Freq_img)), cmap='gray')
plt.title('Magnitude Spectrum of the Noisy Image')
plt.axis('off')


Freq_img_shift = np.fft.fftshift(Freq_img) # shift the zero frequency component to the center of the spectrum

plt.subplot(1,3,3)
plt.imshow(np.log(np.abs(Freq_img_shift)), cmap='gray')
plt.title('Magnitude Spectrum of the Noisy Image (Shifted)')
plt.axis('off')
plt.tight_layout()
plt.show()

M,N = Freq_img.shape
# اطلع ابعاد الصورة في المجال الترددي
H = np.zeros((M,N), dtype= np.float32) 
D0 = 50 # control the extent of smoothing 
for u in range(M):
    for v in range(N):
        D = np.sqrt((u - M/2)**2 + (v - N/2)**2) # calculate the distance from the center of the frequency spectrum
        if D <= D0:
            H[u,v] = 1 # low pass filter
        else:
            H[u,v] = 0 # high pass filter
# H is the ideal low pass filter in the frequency domain
plt.imshow(H, cmap='gray')
plt.title('Ideal Low Pass Filter (D0=50)')
plt.axis('off')
plt.tight_layout()
plt.show()

# perform element-wise multiplication in the frequency domain المتطلب رقم ثلاثة 
# نضرب صورتنا في المجال الترددي في الفلتر الي سويناه
# عشان تعطينا الصورة المفلترة في المجال الترددي
Filtered_freq_img= Freq_img_shift * H

plt.figure(figsize=(15,5))
plt.subplot(1,3,1)
plt.imshow(np.log1p(np.abs(Filtered_freq_img)), cmap='gray')
plt.title('Magnitude Spectrum of the Filtered Image in the Frequency Domain')
plt.axis('off')


Filtered_freq_img_shift_back = np.fft.ifftshift(Filtered_freq_img) # shift back the zero frequency component to the original position

plt.subplot(1,3,2)
plt.imshow(np.log1p(np.abs(Filtered_freq_img_shift_back)), cmap='gray')
plt.title('Magnitude Spectrum of the Filtered Image (Shifted Back)')
plt.axis('off')

# اخر خطوة في بارت بي 
# نرجع الصورة المفلترة في المجال الترددي الى المجال المكاني عشان نشوف النتيجة
filtered_freqImg2spatialImg =np.abs(np.fft.ifft2(Filtered_freq_img_shift_back))# convert back to spatial domain
plt.subplot(1,3,3)
plt.imshow(filtered_freqImg2spatialImg, cmap='gray') 
plt.title('Filtered Image in the Spatial Domain')
plt.axis('off')
plt.tight_layout()
plt.show()
# so far median filter show the best result in removing the salt and pepper noise i applied earlier 
# median is better than low pass filter and mean filter in removing salt and pepper noise


## Part 2 edge detection techniques
# 1 sobel filter is used to detect edges in an image

M_image = cv2.imread("M letter.jpg", cv2.IMREAD_GRAYSCALE)
# define sobel masks
Sobel_x = np.array([[-1,-2,-1],[0,0,0],[1,2,1]])
Sobel_y = np.array([[-1,0,1],[-2,0,2],[-1,0,1]])

# gradient in x direction
Gradient_x = cv2.filter2D(M_image,-1,Sobel_x)
# gradient in y direction
Gradient_y = cv2.filter2D(M_image,-1,Sobel_y)
# magnitude of the gradient and direction 
# طريقة حسابه = جذر وتحته قريدنت اكس تربيع زائد قريدينت واي تربيع 
magnitude = np.sqrt(np.square(Gradient_x)+np.square(Gradient_y))
direction = np.arctan2(Gradient_y, Gradient_x) * (180.0 / np.pi) # convert to degrees

plt.figure(figsize=(10,5))
plt.subplot(2,3,1) # 2 rows and 3 columns طريقة العرض 
plt.imshow(M_image, cmap='gray')
plt.title("original simple image")
plt.axis('off')
plt.subplot(2,3,2)
plt.imshow(Gradient_x, cmap='gray')
plt.title("Gradient in x direction")
plt.axis('off')
plt.subplot(2,3,3)
plt.imshow(Gradient_y, cmap='gray')
plt.title("Gradient in y direction")
plt.axis('off')
plt.subplot(2,3,4)
plt.imshow(magnitude, cmap='gray')
plt.title("Magnitude of the Gradient")
plt.axis('off')
plt.subplot(2,3,5)
plt.imshow(direction, cmap='gray')
plt.title("Direction of the Gradient")
plt.axis('off')

plt.tight_layout()
plt.show()

img_with_complex_edge =cv2.imread("image2.jpg", cv2.IMREAD_GRAYSCALE)
Gradient_x_complex = cv2.filter2D(img_with_complex_edge,-1,Sobel_x)
Gradient_y_complex = cv2.filter2D(img_with_complex_edge,-1,Sobel_y)
magnitude_complex = np.sqrt(np.square(Gradient_x_complex)+np.square(Gradient_y_complex))
direction_complex = np.arctan2(Gradient_y_complex, Gradient_x_complex) * (180.0 / np.pi) 

plt.figure(figsize=(10,5))
plt.subplot(2,3,1)
plt.imshow(img_with_complex_edge, cmap='gray')
plt.title("original complex image")
plt.axis('off')
plt.subplot(2,3,2)
plt.imshow(Gradient_x_complex, cmap='gray')
plt.title("Gradient in x direction")
plt.axis('off')
plt.subplot(2,3,3)
plt.imshow(Gradient_y_complex, cmap='gray')
plt.title("Gradient in y direction")
plt.axis('off')
plt.subplot(2,3,4)
plt.imshow(magnitude_complex, cmap='gray')
plt.title("Magnitude of the Gradient")
plt.axis('off')
plt.subplot(2,3,5)
plt.imshow(direction_complex, cmap='gray')
plt.title("Direction of the Gradient")
plt.axis('off')
plt.tight_layout()
plt.show()

# 2 laplacian of gaussian filter is used to detect edges in an image

# first create guassian filter to smooth the image and reduce noise
img1 = cv2.GaussianBlur(M_image,(3,3),0) # kernel size 3*3 and sigma = 0
laplacian_filtered_img1 = cv2.Laplacian(img1, cv2.CV_16S,ksize=3) 
# apply laplacian filter to the smoothed image
plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.imshow(M_image, cmap='gray')
plt.title("Original simple Image")
plt.axis('off')
plt.subplot(1,2,2)
plt.imshow(laplacian_filtered_img1, cmap='gray')
plt.title("Laplacian of Gaussian Filtered Image")
plt.axis('off')
plt.tight_layout()
plt.show()

img2 = cv2.GaussianBlur(img_with_complex_edge,(3,3),0)
laplacian_filtered_img2 = cv2.Laplacian(img2, cv2.CV_16S,ksize=3)

plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.imshow(img_with_complex_edge, cmap='gray')
plt.title("Original complex Image")
plt.axis('off')
plt.subplot(1,2,2)
plt.imshow(laplacian_filtered_img2, cmap='gray')
plt.title("Laplacian of Gaussian Filtered Image")
plt.axis('off')
plt.tight_layout()
plt.show()

# 3 canny edge detection is used to detect edges in an image

# first we will apply gaussian blur to the image to reduce noise
blured_img1 = cv2.GaussianBlur(M_image,(5,5),1.1) # kernel size 5*5 and sigma = 1.1
# كل ما زادت الما زادت سعة الكيرنل زادت كمية التمويه في الصورة

# sobel filter to find the gradient in x and y direction
Gradient_x_blured_img1= cv2.filter2D(blured_img1,-1,Sobel_x)
Gradient_y_blured_img1 = cv2.filter2D(blured_img1,-1,Sobel_y)
# calculate the magnitude and direction of the gradient
magnitude_img1 = np.sqrt(np.square(Gradient_x_blured_img1)+np.square(Gradient_y_blured_img1))
direction_img1 = np.arctan2(Gradient_y_blured_img1, Gradient_x_blured_img1) * (180.0 / np.pi) 
# apply non-maximum suppression to thin the edges
supressed_edges_img1 = np.zeros_like(magnitude_img1)
for i in range(1, magnitude_img1.shape[0]-1):
    for j in range(1, magnitude_img1.shape[1]-1):
        angle = direction_img1[i,j]
        if (0 <= angle < 22.5) or (157.5 <= angle <= 180): # الزاوية بين 0 و 22.5 أو بين 157.5 و 180 درجة
            neighbors = [magnitude_img1[i, j-1], magnitude_img1[i, j+1]]
        elif (22.5 <= angle < 67.5): # الزاوية بين 22.5 و 67.5 درجة
            neighbors = [magnitude_img1[i-1, j-1], magnitude_img1[i+1, j+1]]
        elif (67.5 <= angle < 112.5): # الزاوية بين 67.5 و 112.5 درجة
            neighbors = [magnitude_img1[i-1, j], magnitude_img1[i+1, j]]
        else: # الزاوية بين 112.5 و 157.5 درجة
            neighbors = [magnitude_img1[i+1, j-1], magnitude_img1[i-1, j+1]]
        # عملية مقارنة بين قيمة البكسل الحالي وقيمة الجيران 
        if magnitude_img1[i, j] >= max(neighbors):
            # اذا كانت قيمة البكسل الحالي أكبر من أو تساوي أكبر قيمة بين الجيران، نحتفظ بها في الصورة الناتجة
            supressed_edges_img1[i, j] = magnitude_img1[i, j]
# apply double thresholding to determine potential edges
low_threshold = 0.1 * supressed_edges_img1.max()
high_threshold = 0.3 * supressed_edges_img1.max()
strong_edges_img1 = (supressed_edges_img1 > high_threshold)
# الحواف الضعيفة هي الحواف التي تكون قيمتها بين العتبة المنخفضة والعالية
weak_edges_img1 = ((supressed_edges_img1 >= low_threshold) & (supressed_edges_img1 < high_threshold))

final_edges_img1 = np.zeros_like(supressed_edges_img1)
final_edges_img1[strong_edges_img1] = 255 # الحواف القوية نضعها بقيمة 255 (أبيض)
# الحواف الضعيفة نضعها بقيمة 255 فقط إذا كانت متصلة بحافة قوية
for i in range(1, final_edges_img1.shape[0]-1):
    for j in range(1, final_edges_img1.shape[1]-1):
        if weak_edges_img1[i,j]:
            if np.any(strong_edges_img1[i-1:i+2, j-1:j+2]):
                final_edges_img1[i,j] = 255
plt.figure(figsize=(10,5))
plt.subplot(2,3,1)
plt.imshow(M_image, cmap='gray')
plt.title("Original simple Image")
plt.axis('off')
plt.subplot(2,3,2)
plt.imshow(blured_img1, cmap='gray')
plt.title("Blured Image")
plt.axis('off') 
plt.subplot(2,3,3)
plt.imshow(magnitude_img1, cmap='gray')
plt.title("Magnitude of the Gradient")
plt.axis('off')
plt.subplot(2,3,4)
plt.imshow(direction_img1, cmap='gray')
plt.title("Direction of the Gradient")
plt.axis('off')
plt.subplot(2,3,5)
plt.imshow(supressed_edges_img1, cmap='gray')
plt.title("edge suppression")
plt.axis('off')
plt.subplot(2,3,6)
plt.imshow(final_edges_img1, cmap='gray')
plt.title("Final result of Canny Edge Detection")
plt.axis('off')
plt.tight_layout()
plt.show()

# now we will apply canny edge detection to the complex image
blured_img2 = cv2.GaussianBlur(img_with_complex_edge,(5,5),1.1)
Gradient_x_blured_img2= cv2.filter2D(blured_img2,-1,Sobel_x)
Gradient_y_blured_img2 = cv2.filter2D(blured_img2,-1,Sobel_y)
magnitude_img2 = np.sqrt(np.square(Gradient_x_blured_img2)+np.square(Gradient_y_blured_img2))
direction_img2 = np.arctan2(Gradient_y_blured_img2, Gradient_x_blured_img2) * (180.0 / np.pi)

supressed_edges_img2 = np.zeros_like(magnitude_img2)

for i in range(1, magnitude_img2.shape[0]-1):
    for j in range(1, magnitude_img2.shape[1]-1):
        angle = direction_img2[i,j]
        if (0 <= angle < 22.5) or (157.5 <= angle <= 180): # الزاوية بين 0 و 22.5 أو بين 157.5 و 180 درجة
            neighbors = [magnitude_img2[i, j-1], magnitude_img2[i, j+1]]
        elif (22.5 <= angle < 67.5): # الزاوية بين 22.5 و 67.5 درجة
            neighbors = [magnitude_img2[i-1, j-1], magnitude_img2[i+1, j+1]]
        elif (67.5 <= angle < 112.5): # الزاوية بين 67.5 و 112.5 درجة
            neighbors = [magnitude_img2[i-1, j], magnitude_img2[i+1, j]]
        else: # الزاوية بين 112.5 و 157.5 درجة
            neighbors = [magnitude_img2[i+1, j-1], magnitude_img2[i-1, j+1]]
        # عملية مقارنة بين قيمة البكسل الحالي وقيمة الجيران 
        if magnitude_img2[i, j] >= max(neighbors):
            # اذا كانت قيمة البكسل الحالي أكبر من أو تساوي أكبر قيمة بين الجيران، نحتفظ بها في الصورة الناتجة
            supressed_edges_img2[i, j] = magnitude_img2[i, j]
low_threshold_2 = 0.1 * supressed_edges_img2.max()
high_threshold_2 = 0.3 * supressed_edges_img2.max()
strong_edges_img2 = (supressed_edges_img2 > high_threshold_2)
# الحواف الضعيفة هي الحواف التي تكون قيمتها بين العتبة المنخفضة والعالية
weak_edges_img2 = ((supressed_edges_img2 >= low_threshold_2) & (supressed_edges_img2 < high_threshold_2))

final_edges_img2 = np.zeros_like(supressed_edges_img2)
final_edges_img2[strong_edges_img2] = 255 # الحواف القوية نضعها بقيمة 255 (أبيض)
# الحواف الضعيفة نضعها بقيمة 255 فقط إذا كانت متصلة بحافة قوية
for i in range(1, final_edges_img2.shape[0]-1):
    for j in range(1, final_edges_img2.shape[1]-1):
        if weak_edges_img2[i,j]:
            if np.any(strong_edges_img2[i-1:i+2, j-1:j+2]):
                final_edges_img2[i,j] = 255
plt.figure(figsize=(10,5))
plt.subplot(2,3,1)
plt.imshow(img_with_complex_edge, cmap='gray')
plt.title("Original complex Image")
plt.axis('off')
plt.subplot(2,3,2)
plt.imshow(blured_img2, cmap='gray')
plt.title("Blured Image")
plt.axis('off') 
plt.subplot(2,3,3)
plt.imshow(magnitude_img2, cmap='gray')
plt.title("Magnitude of the Gradient")
plt.axis('off')
plt.subplot(2,3,4)
plt.imshow(direction_img2, cmap='gray')
plt.title("Direction of the Gradient")
plt.axis('off')
plt.subplot(2,3,5)
plt.imshow(supressed_edges_img2, cmap='gray')
plt.title("edge suppression")
plt.axis('off')
plt.subplot(2,3,6)
plt.imshow(final_edges_img2, cmap='gray')
plt.title("Final result of Canny Edge Detection")
plt.axis('off')
plt.tight_layout()
plt.show()