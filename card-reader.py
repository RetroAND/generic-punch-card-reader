# card-reader.py
#
# Original program written by David Bonham
# Originally published in segments as part of an article at https://iclces.uk/articles/reading_a_punched_card.html
# Released under GPL3 in 13/11/2025 (dd/mm/yyyy) with the consent of the author


import matplotlib.pyplot as plt
import Image
import ImageDraw
import sys
import numpy

# The card dimensions, in inches x 100

CARDWIDTH=7375            # The width of the card
CARDHEIGHT=3250           # The height of the card
HOLEWIDTH=54              # The width of a punched hole
HOLEHEIGHT=124            # The height of a punched hole
COLSPACING=87             # Horizontal separation of hole centres
ROWSPACING=CARDHEIGHT/13  # Vertical separation of hole centres
FIRSTCOLUMN=250           # Centre of first column of holes

# Encoding section

def C(l):
    m = {0:  0b001000000000, 1:   0b000100000000, 2:   0b000010000000,
         3:  0b000001000000, 4:   0b000000100000, 5:   0b000000010000,
         6:  0b000000001000, 7:   0b000000000100, 8:   0b000000000010,
         9:  0b000000000001, 'R': 0b100000000000, 'X': 0b010000000000
        }

    return sum([m[i] for i in l])

# ICL Specific code

codes = {
    C([]):        ' ',
    C([0]):       '0',
    C([1]):       '1',
    C([2]):       '2',
    C([3]):       '3',
    C([4]):       '4',
    C([5]):       '5',
    C([6]):       '6',
    C([7]):       '7',
    C([8]):       '8',
    C([9]):       '9',
    C(['R']):     '&',
    C(['R',0]):   '&', # Undocumented but seems to match our cards
    C([3,8]):     '#',
    C([4,8]):     '@',
    C([5,8]):     '(',
    C([6,8]):     ')',
    C([7,8]):     ']',
    C(['R',1]):   'A',
    C(['R',2]):   'B',
    C(['R',3]):   'C',
    C(['R',4]):   'D',
    C(['R',5]):   'E',
    C(['R',6]):   'F',
    C(['R',7]):   'G',
    C(['R',8]):   'H',
    C(['R',9]):   'I',
    C(['X',1]):   'J',
    C(['X',2]):   'K',
    C(['X',3]):   'L',
    C(['X',4]):   'M',
    C(['X',5]):   'N',
    C(['X',6]):   'O',
    C(['X',7]):   'P',
    C(['X',8]):   'Q',
    C(['X',9]):   'R',
    C([0,2]):     'S',
    C([0,3]):     'T',
    C([0,4]):     'U',
    C([0,5]):     'V',
    C([0,6]):     'W',
    C([0,7]):     'X',
    C([0,8]):     'Y',
    C([0,9]):     'Z',
    C(['X']):     '-',
    C(['X',0]):   '"',
    C([0,1]):     '/',
    C(['R',2,8]): '+',
    C(['R',3,8]): '.',
    C(['R',4,8]): ';',
    C(['R',5,8]): ':',
    C(['R',6,8]): ',',
    C(['R',7,8]): '!',
    C(['X',2,8]): '[',
    C(['X',3,8]): '$',
    C(['X',4,8]): '*',
    C(['X',5,8]): '>',
    C(['X',6,8]): '<',
    C(['X',7,8]): '^',        # Should be up arrow
    C([0,2,8]):   u'\u00A3',  # UK pounds sign
    C([0,3,8]):   ',',
    C([0,4,8]):   '%',
    C([0,5,8]):   '?',
    C([0,6,8]):   '=',
    C([0,7,8]):   '~',        # Should be left arrow
}

# Background differentiation

def plot_brightness():

    # Get the photograph of the punched card named on the command line
    image = Image.open(sys.argv[1])
    bitmap = image.load()

    # We'll build a histogram of the brightness of the pixels
    histogram = [0 for i in range(256)]

    for col in range(image.size[0]):
        for row in range(image.size[1]):

            # Get the red/green/blue components of each pixel and
            # calculate a naive brightness
            r, g, b = bitmap[col, row]
            brightness = (r + g + b) / 3

            # Build the histogram pixel by pixel
            histogram[brightness] += 1

    # The simplest possible plot will suffice.
    plt.plot (range(256), histogram)
    plt.ylabel('Pixels')
    plt.xlabel('Brightness')
    plt.save('brightness_histogram.png')

THRESHOLD=220
def pixel_is_bright(pixel):
    r, g, b = pixel
    return (r + g + b) / 3 > THRESHOLD

# Card edge detection

def find_edge(image, start, direction):
    """Find an edge of the punched card.

    Find the pixel at which we transition from background to punched
    card.

    image     - the Image object to search, known to be centred on the card
    start     - a position on the background, typically an image edge
    direction - a tuple (dx,dy) defining the direction of the search

    returns a tuple (x,y) being a pixel on the edge of the card
    """
    # Get an API that provides fast access to the pixels:
    bitmap = image.load()

    # Unpack the arguments
    dx, dy = direction
    maxx, maxy = image.size

    # We haven't yet found an edge
    edge = None

    # Start where we were asked to and advance by the given vector
    # until we either run out of image or we find a pixel belonging
    # to the card

    x, y = start
    while not edge and 0 <= x < maxx and 0 <= y < maxy:

        if pixel_is_bright(bitmap[x, y]):
            x += dx
            y += dy
        else:
            edge = (x, y)

    return edge

# Card Corner Search

def two_points_on_edge(image, image_edge_midpoint, shift, direction_vector):

    width, height = image.size
    edge_mx, edge_my = image_edge_midpoint
    dx, dy = direction_vector

    # Given the midpoint of the edge, select two points one quarter
    # of the image size away in either direction.
    edge_a = (edge_mx + shift*dy, edge_my + shift*dx)
    edge_b = (edge_mx - shift*dy, edge_my - shift*dx)

    # Find the card edge at each of these two positions
    card_a = find_edge(image, edge_a, direction_vector)
    card_b = find_edge(image, edge_b, direction_vector)

    return (card_a, card_b)

def corner_of_edges(edge_a, edge_b):

   a1, a2 = edge_a
   Aa = a2[1] - a1[1]
   Ba = a1[0] - a2[0]
   Ca = Aa*a1[0] + Ba*a1[1]

   b1, b2 = edge_b
   Ab = b2[1] - b1[1]
   Bb = b1[0] - b2[0]
   Cb = Ab*b1[0] + Bb*b1[1]

   D = Aa*Bb - Ab*Ba
   x = (Bb*Ca - Ba*Cb) / D
   y = (Aa*Cb - Ab*Ca) / D

   return (x, y)

def card_corners(image):

    width, height = image.size

    image_top    = (width/2, 0)
    image_left   = (0, height/2)
    image_bottom = (width/2, height-1)
    image_right  = (width-1, height/2)

    card_top    = two_points_on_edge(image, image_top,    50, (0, 1))
    card_left   = two_points_on_edge(image, image_left,   50, (1, 0))
    card_bottom = two_points_on_edge(image, image_bottom, 50, (0, -1))
    card_right  = two_points_on_edge(image, image_right,  50, (-1, 0))

    tl = corner_of_edges(card_left, card_top)
    tr = corner_of_edges(card_top, card_right)
    br = corner_of_edges(card_right, card_bottom)
    bl = corner_of_edges(card_bottom, card_left)

    card_top    = two_points_on_edge(image, ((tl[0] + tr[0])/2, 0), (tr[0]-tl[0])*3/8, (0, 1))
    card_left   = two_points_on_edge(image, (0, (tl[1] + bl[1])/2), (bl[1]-tl[1])*3/8, (1, 0))
    card_bottom = two_points_on_edge(image, ((bl[0] + br[0])/2, height-1), (br[0]-bl[0])*3/8, (0, -1))
    card_right  = two_points_on_edge(image, (width-1, (tr[1] + br[1])/2), (br[1]-tr[1])*3/8, (-1,0))

    tl = corner_of_edges(card_left, card_top)
    tr = corner_of_edges(card_top, card_right)
    br = corner_of_edges(card_right, card_bottom)
    bl = corner_of_edges(card_bottom, card_left)

    return (tl, tr, br, bl)

# Normalizing card image

def perspective_transform(given, wanted):

    aij = []
    for i in range(4):
        x, y = given[i]
        X, Y = wanted[i]
        aij.append([x, y, 1, 0, 0, 0, -X*x, -X*y])
        aij.append([0, 0, 0, x, y, 1, -Y*x, -Y*y])

    A = numpy.matrix(aij, dtype=numpy.float)
    B = numpy.array(wanted).reshape(8)

    P = numpy.dot(numpy.linalg.inv(A), B)
    return numpy.array(P).reshape(8)

def corrected_card_image(image_path):

    image = Image.open(image_path)

    # Locate the corners of the projected card rectangle
    corners = card_corners(image)

    # The location of the corners of a standard punched card
    standard_card = ((0, 0),
                     (CARDWIDTH, 0),
                     (CARDWIDTH, CARDHEIGHT),
                     (0, CARDHEIGHT))

    # The perspective transform between the two
    transform = perspective_transform (standard_card, corners)

    # Transform the quadrilateral of the projected card in the image
    # into a rectangle CARDWIDTH by CARDHEIGHT.
    new_image = image.transform(
        (CARDWIDTH, CARDHEIGHT),
        Image.PERSPECTIVE,
        transform,
        Image.BICUBIC)

    return new_image

# Locate Punched holes

def locate_holes(image_pathname):

    # Our punched card
    image = corrected_card_image(image_pathname)
    bitmap = image.load()

    # A graphics context for drawing our decisions on the image
    graphics_context = ImageDraw.Draw(image)

    # There are eighty columns on the card.
    for col in range(80):

        # If you divide the card into thirteen equally spaced rows, the
        # holes occupy rows 1 to 13.
        for row in range(1,13):

            # The expected centre of this hole
            x = FIRSTCOLUMN + col*COLSPACING
            y = CARDHEIGHT*row / 13

            if pixel_is_bright(bitmap[x,y]):

                # Pixel is bright so this is a hole. Draw a 30x60 solid
                # rectangle at its centre
                graphics_context.rectangle(((x-15, y-30), (x+15, y+30)), fill='red')

            else:

                # Pixel is dark so this is not a hole.
                graphics_context.rectangle(((x-HOLEWIDTH/2, y-HOLEHEIGHT/2),
                                            (x+HOLEWIDTH/2, y+HOLEHEIGHT/2)),
                                           outline='red')

    image.save("punchedcard_holes.png")

def decode(image_pathname):

    text = ''
    # Our punched card
    image = corrected_card_image(image_pathname)
    bitmap = image.load()

    # There are eighty columns on the card.
    for col in range(80):

        # Each time we find a hole, we accumulate its value here:
        code = 0

        # If you divide the card into thirteen equally spaced rows, the
        # holes occupy rows 1 to 13. Process each row in turn
        for row in range(1,13):

          # The expected centre of this hole
          x = FIRSTCOLUMN + col*COLSPACING
          y = CARDHEIGHT*row / 13

          if pixel_is_bright(bitmap[x,y]):
            bit_position = 12 - row
            code |= (1 << bit_position)

        # Look the code up in our character map
        text += codes[code]

    return text

if __name__ == '__main__':
    print decode ('punchedcard_original.jpg')