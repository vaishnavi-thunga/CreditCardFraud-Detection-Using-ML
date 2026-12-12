from django.db import models
from django.conf import settings


class Dataset(models.Model):

    DATASET_TYPES = [

        ('standard', 'Standard Credit Card Dataset'),

        ('sequential', 'Sequential Transaction Dataset')

    ]

    user = models.ForeignKey(

        settings.AUTH_USER_MODEL,

        on_delete=models.CASCADE,

        related_name='datasets'

    )

    name = models.CharField(max_length=200)

    file = models.FileField(
        upload_to='datasets/'
    )

    dataset_type = models.CharField(

        max_length=20,

        choices=DATASET_TYPES,

        default='standard'

    )

    has_labels = models.BooleanField(
        default=True
    )

    total_transactions = models.PositiveIntegerField(
        default=0
    )

    genuine_transactions = models.PositiveIntegerField(
        default=0
    )

    fraud_transactions = models.PositiveIntegerField(
        default=0
    )

    uploaded_at = models.DateTimeField(
        auto_now_add=True
    )

    class Meta:

        ordering = ['-uploaded_at']

    def __str__(self):

        return self.name

    @property
    def fraud_rate(self):

        if not self.has_labels:

            return None

        if self.total_transactions == 0:

            return 0

        return round(

            self.fraud_transactions
            / self.total_transactions
            * 100,

            4

        )


class Prediction(models.Model):

    user = models.ForeignKey(

        settings.AUTH_USER_MODEL,

        on_delete=models.CASCADE,

        related_name='predictions'

    )

    amount = models.FloatField()

    transaction_time = models.FloatField()

    algorithm = models.CharField(
        max_length=100
    )

    prediction = models.PositiveSmallIntegerField(

        choices=[

            (0, 'Genuine'),

            (1, 'Fraudulent')

        ]

    )

    fraud_probability = models.FloatField()

    genuine_probability = models.FloatField()

    created_at = models.DateTimeField(
        auto_now_add=True
    )

    class Meta:

        ordering = ['-created_at']

    def __str__(self):

        return (
            f"{self.user.username} - "
            f"{self.get_prediction_display()}"
        )


class BulkPrediction(models.Model):

    ALGORITHM_CHOICES = [

        ('naive_bayes', 'Gaussian Naive Bayes'),

        ('autoencoder', 'Autoencoder'),

        ('hmm', 'Hidden Markov Model')

    ]

    user = models.ForeignKey(

        settings.AUTH_USER_MODEL,

        on_delete=models.CASCADE,

        related_name='bulk_predictions'

    )

    dataset = models.ForeignKey(

        Dataset,

        on_delete=models.CASCADE,

        related_name='bulk_results'

    )

    algorithm = models.CharField(

        max_length=30,

        choices=ALGORITHM_CHOICES

    )

    total_transactions = models.PositiveIntegerField(
        default=0
    )

    analysed_transactions = models.PositiveIntegerField(
        default=0
    )

    genuine_transactions = models.PositiveIntegerField(
        default=0
    )

    fraud_transactions = models.PositiveIntegerField(
        default=0
    )

    skipped_transactions = models.PositiveIntegerField(
        default=0
    )

    fraud_rate = models.FloatField(
        default=0
    )

    result_file = models.FileField(
        upload_to='prediction_results/'
    )

    created_at = models.DateTimeField(
        auto_now_add=True
    )

    class Meta:

        ordering = ['-created_at']

    def __str__(self):

        return (
            f"{self.dataset.name} - "
            f"{self.get_algorithm_display()}"
        )